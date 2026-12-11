"""Standalone Safetensors Runtime & Dynamic Intent Gating for Dual-Slot NS-LoRA.

Supports < 0.05 s zero-reload dynamic gating of the human-cadence adapter slot (`alpha_hum`)
orthogonal to the null-space-projected capability adapter slot (`alpha_cap`), without
requiring pickle-based `torch.load`.

License: MIT
Author: Chenchen Wang (ORCID: 0009-0005-4884-3861)
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file


class DualSlotNSLoRALinear(nn.Module):
    """Runtime wrapper executing base linear + gated `hum` and null-space-projected `cap` LoRA slots."""

    def __init__(
        self,
        base_linear: nn.Linear,
        hum_A: torch.Tensor,
        hum_B: torch.Tensor,
        cap_A: torch.Tensor,
        cap_B: torch.Tensor,
        U_true: torch.Tensor | None = None,
        rank: int = 16,
        alpha: float = 32.0,
        alpha_hum: float = 1.0,
        alpha_cap: float = 1.0,
    ) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.scaling = float(alpha) / float(rank)
        self.alpha_hum = float(alpha_hum)
        self.alpha_cap = float(alpha_cap)

        dev = base_linear.weight.device
        dt = base_linear.weight.dtype if base_linear.weight.is_floating_point() else torch.bfloat16

        self.register_buffer("hum_A", hum_A.to(device=dev, dtype=dt).contiguous(), persistent=False)
        self.register_buffer("hum_B", hum_B.to(device=dev, dtype=dt).contiguous(), persistent=False)
        self.register_buffer("cap_A", cap_A.to(device=dev, dtype=dt).contiguous(), persistent=False)

        # Pre-project cap_B onto the exact orthogonal complement (I - U_true U_true^T) in FP32 once at load time
        cb_f = cap_B.float()
        if U_true is not None:
            u_f = U_true.float()
            cb_f = cb_f - u_f @ (u_f.T @ cb_f)
        self.register_buffer("cap_B_proj", cb_f.to(device=dev, dtype=dt).contiguous(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        if self.alpha_hum != 0.0:
            dh = F.linear(F.linear(x, self.hum_A), self.hum_B) * (self.scaling * self.alpha_hum)
            out = out + dh
        if self.alpha_cap != 0.0:
            dc = F.linear(F.linear(x, self.cap_A), self.cap_B_proj) * (self.scaling * self.alpha_cap)
            out = out + dc
        return out


def _resolve_layers_root(model: nn.Module) -> nn.ModuleList:
    for attr_chain in (
        ("model", "language_model", "layers"),
        ("model", "layers"),
        ("language_model", "layers"),
        ("layers",),
    ):
        cur = model
        ok = True
        for part in attr_chain:
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and isinstance(cur, nn.ModuleList):
            return cur
    raise AttributeError("Could not locate decoder ModuleList (`model.language_model.layers` or `model.layers`).")


@torch.no_grad()
def attach_dual_slot_ns_lora(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    alpha_hum: float = 1.0,
    alpha_cap: float = 1.0,
) -> dict[str, DualSlotNSLoRALinear]:
    """Attach `ns_lora_dual_slot.safetensors` + `period_subspaces_k8.safetensors` onto a loaded base model."""
    adir = Path(adapter_dir)
    meta = json.loads((adir / "ns_lora_metadata.json").read_text(encoding="utf-8"))
    slot_tensors = load_file(str(adir / "ns_lora_dual_slot.safetensors"))
    sub_tensors = load_file(str(adir / "period_subspaces_k8.safetensors"))

    layers = _resolve_layers_root(model)
    attached: dict[str, DualSlotNSLoRALinear] = {}

    for mk, m_info in meta["modules"].items():
        # mk has format "layers.<idx>.<rel_path>"
        _, idx_s, rel_path = mk.split(".", 2)
        block = layers[int(idx_s)]
        submod = block.get_submodule(rel_path)
        if isinstance(submod, DualSlotNSLoRALinear):
            base_lin = submod.base_linear
        elif isinstance(submod, nn.Linear):
            base_lin = submod
        else:
            raise TypeError(f"Expected nn.Linear at {mk}, got {type(submod)}")

        u_key = f"{mk}.U_true"
        u_true = sub_tensors[u_key] if (u_key in sub_tensors and m_info["cap"].get("proj_mode") == "true_nullspace") else None

        wrapped = DualSlotNSLoRALinear(
            base_lin,
            hum_A=slot_tensors[f"{mk}.hum.lora_A"],
            hum_B=slot_tensors[f"{mk}.hum.lora_B"],
            cap_A=slot_tensors[f"{mk}.cap.lora_A"],
            cap_B=slot_tensors[f"{mk}.cap.lora_B"],
            U_true=u_true,
            rank=int(m_info.get("rank_per_slot", 16)),
            alpha=float(m_info.get("alpha_per_slot", 32.0)),
            alpha_hum=alpha_hum,
            alpha_cap=alpha_cap,
        )
        block.set_submodule(rel_path, wrapped)
        attached[mk] = wrapped
    return attached


def set_hum_scale(model: nn.Module, alpha_hum: float, alpha_cap: float | None = None) -> int:
    """Adjust `alpha_hum` (e.g., 1.0 for scientific prose, 0.0 for pure code/Olympiad math) in < 0.05 s."""
    updated = 0
    for mod in model.modules():
        if isinstance(mod, DualSlotNSLoRALinear):
            mod.alpha_hum = float(alpha_hum)
            if alpha_cap is not None:
                mod.alpha_cap = float(alpha_cap)
            updated += 1
    return updated
