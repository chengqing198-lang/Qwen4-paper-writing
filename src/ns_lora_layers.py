import os
"""Null-Space Projected Multi-Adapter LoRA (`NullSpaceLoRALinear`) & Period-Boundary Subspace Extractor.

Implements:
1. Modular named LoRA slots (`hum`, `cap`) on upper-mid & late decoder blocks (`0.40L .. 1.00L`),
   allowing zero-reload hot-swapping across all 2x2 SFT factorial arms, Random-Subspace Negative Control,
   and Stage-2 MDV-GRPO vs CapOnly-GRPO.
2. Exact analytical orthogonal null-space left-projection on residual-writing projections
   (`self_attn.o_proj`, `linear_attn.out_proj`, `mlp.shared_expert.down_proj`):
       Δy_cap = (α/r) * (I - U_k U_k^T) (B_cap A_cap x)
   guaranteeing U_k^T Δy_cap == 0 to floating-point machine epsilon at O(k * d) cost.
"""
from contextlib import ExitStack
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+")


class LoRASlot(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0, device: str = "cuda:0"):
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_features), dtype=torch.bfloat16, device=device))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.rank), dtype=torch.bfloat16, device=device))
        self.enabled: bool = False
        self.proj_mode: str = "none"  # "none" | "true_nullspace" | "random_nullspace"
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, seed: int = 71241) -> None:
        gen = torch.Generator(device=self.lora_A.device).manual_seed(seed)
        bound = 1.0 / math.sqrt(self.lora_A.shape[1])
        self.lora_A.uniform_(-bound, bound, generator=gen)
        self.lora_B.zero_()


class NullSpaceLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, is_residual_writer: bool, rank: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base_linear = base_linear
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.is_residual_writer = bool(is_residual_writer)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.adapters = nn.ModuleDict({
            "hum": LoRASlot(self.in_features, self.out_features, rank=rank, alpha=alpha),
            "cap": LoRASlot(self.in_features, self.out_features, rank=rank, alpha=alpha),
        })
        self.register_buffer("U_true", None, persistent=False)
        self.register_buffer("U_rand", None, persistent=False)

    @torch.no_grad()
    def set_subspaces(self, u_true: torch.Tensor, u_rand: torch.Tensor) -> None:
        assert u_true.shape[0] == self.out_features and u_true.shape == u_rand.shape
        self.U_true = u_true.to(device="cuda:0", dtype=torch.float32).contiguous()
        self.U_rand = u_rand.to(device="cuda:0", dtype=torch.float32).contiguous()

    def project_delta(self, delta: torch.Tensor, mode: str) -> torch.Tensor:
        if not self.is_residual_writer or mode == "none":
            return delta
        basis = self.U_true if mode == "true_nullspace" else (self.U_rand if mode == "random_nullspace" else None)
        if basis is None:
            return delta
        df = delta.float()
        # O(k * d) left-projection: (I - U U^T) delta^T
        df = df - (df @ basis) @ basis.T
        return df.to(delta.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        for slot in self.adapters.values():
            if not slot.enabled:
                continue
            h = F.linear(x, slot.lora_A)
            delta = F.linear(h, slot.lora_B) * slot.scaling
            delta = self.project_delta(delta, slot.proj_mode)
            out = out + delta
        return out


# Target linear module names inside each active hybrid Qwen4 / Qwen3.5 decoder block:
INPUT_TARGETS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
)
RESIDUAL_WRITER_TARGETS = (
    "self_attn.o_proj",
    "linear_attn.out_proj",
    "mlp.shared_expert.down_proj",
)


def inject_ns_lora(model: nn.Module, start_layer_frac: float = 0.40, rank: int = 16, alpha: float = 32.0) -> dict[str, NullSpaceLoRALinear]:
    """Wrap target nn.Linear modules in active upper-mid/late blocks with NullSpaceLoRALinear."""
    layers = model.model.layers
    n_layers = len(layers)
    start_idx = int(n_layers * start_layer_frac)
    wrapped: dict[str, NullSpaceLoRALinear] = {}

    for li in range(start_idx, n_layers):
        block = layers[li]
        for rel_name in (*INPUT_TARGETS, *RESIDUAL_WRITER_TARGETS):
            try:
                sub = block.get_submodule(rel_name)
            except AttributeError:
                continue
            if isinstance(sub, NullSpaceLoRALinear):
                wrapped[f"layers.{li}.{rel_name}"] = sub
                continue
            if not isinstance(sub, nn.Linear):
                continue
            is_writer = rel_name in RESIDUAL_WRITER_TARGETS
            ns_mod = NullSpaceLoRALinear(sub, is_residual_writer=is_writer, rank=rank, alpha=alpha)
            block.set_submodule(rel_name, ns_mod)
            wrapped[f"layers.{li}.{rel_name}"] = ns_mod

    return wrapped


def configure_active_slots(
    wrapped: dict[str, NullSpaceLoRALinear],
    *,
    hum_enabled: bool,
    cap_enabled: bool,
    cap_proj_mode: str = "none",
    train_slots: tuple[str, ...] = (),
) -> list[nn.Parameter]:
    """Enable/disable hum and cap slots, set projection mode, and toggle requires_grad cleanly."""
    trainable: list[nn.Parameter] = []
    for mod in wrapped.values():
        h_slot = mod.adapters["hum"]
        c_slot = mod.adapters["cap"]
        h_slot.enabled = hum_enabled
        h_slot.proj_mode = "none"
        c_slot.enabled = cap_enabled
        c_slot.proj_mode = cap_proj_mode if mod.is_residual_writer else "none"

        for sname, slot in (("hum", h_slot), ("cap", c_slot)):
            req = sname in train_slots
            slot.lora_A.requires_grad_(req)
            slot.lora_B.requires_grad_(req)
            if req:
                trainable.extend([slot.lora_A, slot.lora_B])
    return trainable


@torch.no_grad()
def reset_all_slots(wrapped: dict[str, NullSpaceLoRALinear], seed_offset: int = 0) -> None:
    for idx, mod in enumerate(wrapped.values()):
        mod.adapters["hum"].reset_parameters(seed=71241 + seed_offset + idx * 2)
        mod.adapters["cap"].reset_parameters(seed=81241 + seed_offset + idx * 2 + 1)


@torch.no_grad()
def save_adapter_state(wrapped: dict[str, NullSpaceLoRALinear], path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, mod in wrapped.items():
        for sname in ("hum", "cap"):
            slot = mod.adapters[sname]
            state[f"{key}.{sname}.lora_A"] = slot.lora_A.detach().cpu()
            state[f"{key}.{sname}.lora_B"] = slot.lora_B.detach().cpu()
            state[f"{key}.{sname}.meta"] = {"enabled": slot.enabled, "proj_mode": slot.proj_mode}
    tmp = path.with_suffix(".tmp.pt")
    torch.save({"metadata": metadata, "tensors": state}, tmp)
    tmp.replace(path)


@torch.no_grad()
def load_adapter_state(wrapped: dict[str, NullSpaceLoRALinear], path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    tensors = payload["tensors"]
    for key, mod in wrapped.items():
        for sname in ("hum", "cap"):
            slot = mod.adapters[sname]
            slot.lora_A.copy_(tensors[f"{key}.{sname}.lora_A"].to(slot.lora_A.device, dtype=slot.lora_A.dtype))
            slot.lora_B.copy_(tensors[f"{key}.{sname}.lora_B"].to(slot.lora_B.device, dtype=slot.lora_B.dtype))
            m = tensors[f"{key}.{sname}.meta"]
            slot.enabled = bool(m["enabled"])
            slot.proj_mode = str(m["proj_mode"])
    return payload["metadata"]


def verify_nullspace_orthogonality(wrapped: dict[str, NullSpaceLoRALinear]) -> dict:
    """Mathematically verify U_true^T (ΔW_cap x) == 0 across all residual-writing modules."""
    max_true_leak = 0.0
    max_rel_leak = 0.0
    checked = 0
    with torch.no_grad():
        for key, mod in wrapped.items():
            if not mod.is_residual_writer or mod.U_true is None:
                continue
            slot = mod.adapters["cap"]
            # Use random non-zero probe weights & inputs so Δy is non-trivial even before training
            gen = torch.Generator(device="cuda:0").manual_seed(991 + checked)
            x_probe = torch.randn((16, mod.in_features), generator=gen, device="cuda:0", dtype=torch.bfloat16)
            b_probe = torch.randn_like(slot.lora_B)
            raw_delta = F.linear(F.linear(x_probe, slot.lora_A), b_probe) * slot.scaling
            # Float32 exact projection check + BF16 cast check
            df_proj = raw_delta.float() - (raw_delta.float() @ mod.U_true) @ mod.U_true.T
            leak_f32 = float((df_proj @ mod.U_true).abs().max().item())
            bf16_proj = mod.project_delta(raw_delta, "true_nullspace")
            denom = float(raw_delta.float().norm(dim=-1).mean().clamp_min(1e-8).item())
            leak_rel_bf16 = float((bf16_proj.float() @ mod.U_true).norm(dim=-1).mean().item() / denom)
            max_true_leak = max(max_true_leak, leak_f32)
            max_rel_leak = max(max_rel_leak, leak_rel_bf16)
            checked += 1
    return {
        "residual_writers_checked": checked,
        "max_float32_subspace_inner_product": max_true_leak,
        "max_bf16_relative_subspace_leakage": max_rel_leak,
    }


def _period_token_positions_and_next_lengths(tokenizer, text: str, max_tokens: int = 512) -> tuple[list[int], list[int], list[int]]:
    """Locate non-terminal sentence-ending token positions and the word count of each subsequent sentence."""
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if len(WORD_RE.findall(s)) >= 4]
    if len(sents) < 2:
        return [], [], []
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=max_tokens)
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    if len(ids) < 8:
        return [], [], []

    # Map each non-terminal sentence's end character offset to its covering/nearest token index
    positions = []
    next_words = []
    cursor = 0
    for s_idx in range(len(sents) - 1):
        s_str = sents[s_idx]
        found = text.find(s_str, cursor)
        if found < 0:
            continue
        end_char = found + len(s_str) - 1
        cursor = found + len(s_str)
        tok_idx = None
        for ti, (a, b) in enumerate(offsets):
            if a <= end_char < b or (a <= end_char and b >= end_char):
                tok_idx = ti
                break
        if tok_idx is not None and 1 <= tok_idx < len(ids) - 1:
            positions.append(tok_idx)
            next_words.append(len(WORD_RE.findall(sents[s_idx + 1])))
    return ids, positions, next_words


@torch.no_grad()
def extract_and_attach_period_subspaces(
    model: nn.Module,
    tokenizer,
    wrapped: dict[str, NullSpaceLoRALinear],
    human_texts: list[str],
    synth_texts: list[str],
    k_rank: int = 8,
    save_path: Path | None = None,
) -> dict:
    """Extract rank-k period-boundary discourse subspaces U_k across all residual-writing modules in one pass."""
    configure_active_slots(wrapped, hum_enabled=False, cap_enabled=False, train_slots=())
    writers = {k: m for k, m in wrapped.items() if m.is_residual_writer}

    if save_path is not None and save_path.exists():
        saved = torch.load(save_path, map_location="cpu", weights_only=False)
        if set(saved["subspaces"].keys()) == set(writers.keys()) and saved["k_rank"] == k_rank:
            for key, mod in writers.items():
                mod.set_subspaces(saved["subspaces"][key]["U_true"], saved["subspaces"][key]["U_rand"])
            return saved["summary"]

    hum_store: dict[str, list[np.ndarray]] = {k: [] for k in writers}
    syn_store: dict[str, list[np.ndarray]] = {k: [] for k in writers}
    hum_next_lens: list[int] = []

    current_positions: list[int] = []
    current_bucket: dict[str, list[np.ndarray]] | None = None

    def make_hook(wkey: str):
        def _hook(_mod, _inp, out):
            if not current_positions or current_bucket is None:
                return
            out_2d = out[0] if out.ndim == 3 else out
            vecs = out_2d[current_positions, :].detach().float().cpu().numpy()
            current_bucket[wkey].append(vecs)
        return _hook

    with ExitStack() as stack:
        for wkey, wmod in writers.items():
            stack.callback(wmod.base_linear.register_forward_hook(make_hook(wkey)).remove)

        for source_tag, texts, store in (("hum", human_texts, hum_store), ("syn", synth_texts, syn_store)):
            current_bucket = store
            for txt in texts:
                ids, pos, nw = _period_token_positions_and_next_lengths(tokenizer, txt)
                if not pos:
                    continue
                current_positions = pos
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                model(input_ids=inp, use_cache=False)
                if source_tag == "hum":
                    hum_next_lens.extend(nw)
                del inp
            current_positions = []

    next_arr = np.array(hum_next_lens, dtype=np.float64)
    subspaces = {}
    max_orth_err = 0.0

    for idx, (wkey, wmod) in enumerate(sorted(writers.items())):
        H = np.vstack(hum_store[wkey]).astype(np.float64)
        S = np.vstack(syn_store[wkey]).astype(np.float64)
        d_out = H.shape[1]

        # Axis 1: Human - Synthetic period shift
        mu_diff = H.mean(axis=0) - S.mean(axis=0)
        u1 = mu_diff / max(np.linalg.norm(mu_diff), 1e-12)

        # Axis 2: Human next-sentence horizon cadence contrast (short <=15w vs long >=21w)
        sm = next_arr <= 15
        lm = next_arr >= 21
        if sm.any() and lm.any():
            cad = H[sm].mean(axis=0) - H[lm].mean(axis=0)
        else:
            l_centered = np.log1p(next_arr) - np.log1p(next_arr).mean()
            cad = (H - H.mean(0)).T @ l_centered
        cad = cad - np.dot(cad, u1) * u1
        u2 = cad / max(np.linalg.norm(cad), 1e-12)

        B_init = np.column_stack([u1, u2])
        pooled = np.vstack([H - H.mean(0), S - S.mean(0)])
        resid = pooled - (pooled @ B_init) @ B_init.T
        _, _, vt = np.linalg.svd(resid, full_matrices=False)
        extra = vt[: max(0, k_rank - 2)].T
        Q_true, _ = np.linalg.qr(np.column_stack([B_init, extra]))
        U_true = torch.from_numpy(Q_true[:, :k_rank].astype(np.float32))

        rng = np.random.default_rng(71241 + idx * 17)
        Q_rand, _ = np.linalg.qr(rng.standard_normal((d_out, k_rank)))
        U_rand = torch.from_numpy(Q_rand[:, :k_rank].astype(np.float32))

        orth_err = float(torch.linalg.matrix_norm(U_true.T @ U_true - torch.eye(k_rank)).item())
        max_orth_err = max(max_orth_err, orth_err)
        wmod.set_subspaces(U_true, U_rand)
        subspaces[wkey] = {"U_true": U_true.cpu(), "U_rand": U_rand.cpu()}

    summary = {
        "n_residual_writers": len(writers),
        "k_rank": k_rank,
        "n_human_periods": int(len(hum_next_lens)),
        "n_synth_periods": int(sum(arr.shape[0] for arr in syn_store[next(iter(writers))])),
        "max_orthonormality_error": max_orth_err,
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = save_path.with_suffix(".tmp.pt")
        torch.save({"k_rank": k_rank, "summary": summary, "subspaces": subspaces}, tmp)
        tmp.replace(save_path)
    torch.cuda.empty_cache()
    return summary
