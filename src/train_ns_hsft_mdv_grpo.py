"""End-to-End Resumable Dual-Engine Trainer & Evaluator (`NS-HSFT` 2x2 + `MDV-GRPO`) on unified-memory / multi-GPU accelerators.

Trains and evaluates 8 pre-registered experimental arms per engine:
  - M0_Frozen_Baseline: Unmodified starting checkpoint
  - M1_SynthSFT_Unconstrained: Synthetic Expository SFT + Unconstrained Capability LoRA
  - M2_SynthSFT_NullSpace: Synthetic Expository SFT + Period-Subspace Null-Space Capability LoRA
  - M3_HumanSFT_Unconstrained: Authentic Pre-2022 Human Expository SFT + Unconstrained Capability LoRA
  - M4_HumanSFT_RandomNullSpace: Authentic Human Expository SFT + Random Rank-8 Null-Space Capability LoRA
  - M5_NS_HSFT: Authentic Human Expository SFT + True Period-Subspace Null-Space Capability LoRA
  - M6_NS_HSFT_CapOnly_GRPO: M5_NS_HSFT + Stage-2 Capability-Only Verifiable GRPO
  - M7_NS_HSFT_MDV_GRPO: M5_NS_HSFT + Stage-2 Multi-Domain Verifiable Capability & Discourse GRPO
"""
import argparse
import copy
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from build_disjoint_training_mixtures import build_mixtures
from ns_lora_layers import (
    NullSpaceLoRALinear,
    configure_active_slots,
    extract_and_attach_period_subspaces,
    inject_ns_lora,
    load_adapter_state,
    reset_all_slots,
    save_adapter_state,
    verify_nullspace_orthogonality,
)
from uma_trainable_models import load_trainable_uma_backbone
from verifiable_rewards import (
    anchor_recall_exact,
    compute_verifiable_grpo_reward,
    discourse_and_cadence_components,
    get_wmbe_and_stage1_scorers,
    has_degenerative_repetition,
    has_stock_hollow_cliche,
    parse_mcq_prediction,
)

EXP15_ROOT = Path(os.environ.get("EXP15_ROOT", Path(__file__).resolve().parents[1])).resolve()
F2D_BENCH_PATH = Path(os.environ.get("F2D_BENCH_PATH", "data/fact_to_discourse_full.json"))
QUAD_BENCH_PATH = Path(os.environ.get("QUAD_BENCH_PATH", "data/quad_domain_pilot_benchmark_v2_1.json"))


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def mem_used_gib() -> float:
    """Read Linux system memory used (GiB) from /proc/meminfo on unified-memory GB10."""
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
        tot = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", 0)
        return round((tot - avail) / (1024 * 1024), 2)
    except Exception:
        return round(torch.cuda.memory_allocated() / (1024 ** 3), 2)


def format_prompt_for_engine(tokenizer, spec: dict, prompt: str, is_raw_untrained_base: bool = False, raw_base_fallback: str | None = None) -> str:
    if spec["use_chat_template"]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if is_raw_untrained_base and raw_base_fallback is not None:
        return raw_base_fallback
    return f"### Task:\n{prompt.strip()}\n\n### Output:\n"


def enable_selective_checkpointing(model, start_layer_frac: float = 0.40) -> None:
    """Enable non-reentrant gradient checkpointing strictly on active layers (0.40L..L) to drop backward RAM by ~42 GiB."""
    for mod in model.modules():
        if isinstance(mod, torch.nn.Dropout):
            mod.p = 0.0
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    layers = model.model.layers
    start_idx = int(len(layers) * start_layer_frac)
    for li, blk in enumerate(layers):
        if hasattr(blk, "gradient_checkpointing"):
            blk.gradient_checkpointing = li >= start_idx


def encode_sft_pair(tokenizer, spec: dict, prompt: str, target: str, max_seq_len: int = 1408) -> tuple[torch.Tensor, int] | None:
    p_text = format_prompt_for_engine(tokenizer, spec, prompt, is_raw_untrained_base=False)
    eos = tokenizer.eos_token or ""
    t_text = target.strip() + eos
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(t_text, add_special_tokens=False)["input_ids"]
    if len(t_ids) < 4 or len(p_ids) < 1:
        return None
    if len(p_ids) + len(t_ids) > max_seq_len:
        keep_p = max(128, max_seq_len - len(t_ids))
        if keep_p < 128:
            t_ids = t_ids[: max_seq_len - 256]
            keep_p = max_seq_len - len(t_ids)
        # Preserve head & tail of prompt
        half = keep_p // 2
        p_ids = p_ids[:half] + p_ids[-(keep_p - half) :]
    full_ids = p_ids + t_ids
    return (
        torch.tensor([full_ids], dtype=torch.long, device="cuda:0"),
        len(p_ids),
    )


def compute_target_only_sft_loss(model, full_ids: torch.Tensor, prompt_len: int, chunk_size: int = 128) -> torch.Tensor:
    """Exact target-only CausalLM cross-entropy without materializing prompt or full-vocab float32 logits."""
    hidden = model.model(input_ids=full_ids, use_cache=False).last_hidden_state[:, prompt_len - 1 : -1, :]
    targets = full_ids[:, prompt_len:].reshape(-1)
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    n_tok = int(targets.numel())
    losses = []
    for st in range(0, n_tok, chunk_size):
        ed = min(n_tok, st + chunk_size)
        logits_c = model.lm_head(h_flat[st:ed]).float()
        losses.append(F.cross_entropy(logits_c, targets[st:ed], reduction="sum"))
    return torch.stack(losses).sum() / max(1, n_tok)


def run_sft_stage(
    model,
    tokenizer,
    spec: dict,
    wrapped: dict[str, NullSpaceLoRALinear],
    dataset: list[dict],
    *,
    hum_enabled: bool,
    cap_enabled: bool,
    cap_proj_mode: str,
    train_slots: tuple[str, ...],
    n_steps: int,
    grad_accum: int = 4,
    lr: float = 1.6e-4,
    seed: int = 71241,
) -> dict:
    params = configure_active_slots(
        wrapped,
        hum_enabled=hum_enabled,
        cap_enabled=cap_enabled,
        cap_proj_mode=cap_proj_mode,
        train_slots=train_slots,
    )
    assert params, "No trainable LoRA parameters configured"
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)

    rng = random.Random(seed)
    pool = list(dataset)
    rng.shuffle(pool)
    cursor = 0
    losses = []
    t0 = time.perf_counter()
    peak_gib = mem_used_gib()

    model.train()  # Activates selective gradient checkpointing on active layers 16..39 (0.0 dropout)
    try:
        for step in range(n_steps):
            # Cosine LR with 10% warmup
            warmup = max(1, n_steps // 10)
            if step < warmup:
                cur_lr = lr * (step + 1) / warmup
            else:
                prog = (step - warmup) / max(1, n_steps - warmup)
                cur_lr = lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            valid_micro = 0
            attempts = 0
            while valid_micro < grad_accum and attempts < grad_accum * 3:
                item = pool[cursor % len(pool)]
                cursor += 1
                attempts += 1
                if cursor % len(pool) == 0:
                    rng.shuffle(pool)
                enc = encode_sft_pair(tokenizer, spec, item["prompt"], item["target"])
                if enc is None:
                    continue
                inp_ids, p_len = enc
                raw_loss = compute_target_only_sft_loss(model, inp_ids, p_len)
                loss = raw_loss / grad_accum
                if torch.isfinite(loss):
                    loss.backward()
                    step_loss += float(raw_loss.detach().item())
                    valid_micro += 1
                del inp_ids, raw_loss, loss

            if valid_micro > 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                losses.append(step_loss / valid_micro)

            if (step + 1) % 10 == 0 or step == n_steps - 1:
                gc.collect()
                torch.cuda.empty_cache()
                peak_gib = max(peak_gib, mem_used_gib())
    finally:
        model.eval()

    optimizer.zero_grad(set_to_none=True)
    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "steps": n_steps,
        "grad_accum": grad_accum,
        "loss_first5_mean": round(float(np.mean(losses[:5])), 4) if losses else None,
        "loss_last5_mean": round(float(np.mean(losses[-5:])), 4) if losses else None,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "peak_mem_gib": peak_gib,
    }


def snapshot_active_lora_tensors(wrapped: dict[str, NullSpaceLoRALinear]) -> dict[str, torch.Tensor]:
    snap = {}
    with torch.no_grad():
        for key, mod in wrapped.items():
            for sname in ("hum", "cap"):
                slot = mod.adapters[sname]
                snap[f"{key}.{sname}.A"] = slot.lora_A.detach().clone()
                snap[f"{key}.{sname}.B"] = slot.lora_B.detach().clone()
    return snap


def swap_lora_tensors_inplace(wrapped: dict[str, NullSpaceLoRALinear], other: dict[str, torch.Tensor]) -> None:
    """In-place O(1)-memory swap between active policy LoRA and frozen reference LoRA."""
    with torch.no_grad():
        for key, mod in wrapped.items():
            for sname in ("hum", "cap"):
                slot = mod.adapters[sname]
                ka, kb = f"{key}.{sname}.A", f"{key}.{sname}.B"
                tmp_a = slot.lora_A.data.clone()
                slot.lora_A.data.copy_(other[ka])
                other[ka].copy_(tmp_a)
                tmp_b = slot.lora_B.data.clone()
                slot.lora_B.data.copy_(other[kb])
                other[kb].copy_(tmp_b)


def resolve_eos_token_ids(model, tokenizer) -> list[int]:
    ids: list[int] = []
    gcfg = getattr(model, "generation_config", None)
    raw = getattr(gcfg, "eos_token_id", None) if gcfg is not None else None
    if isinstance(raw, (list, tuple)):
        ids.extend(int(x) for x in raw if x is not None)
    elif raw is not None:
        ids.append(int(raw))
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in ids:
        ids.append(int(tokenizer.eos_token_id))
    return ids


def sequence_token_logprobs(model, full_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Compute per-token log-probabilities strictly on generated response tokens [prompt_len .. T-1]."""
    hidden = model.model(input_ids=full_ids, use_cache=False).last_hidden_state[:, prompt_len - 1 : -1, :]
    logits = model.lm_head(hidden).float()
    targets = full_ids[:, prompt_len:]
    logp = F.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
    del hidden, logits, logp
    return tok_lp


def run_grpo_stage(
    model,
    tokenizer,
    spec: dict,
    wrapped: dict[str, NullSpaceLoRALinear],
    rl_prompts: list[dict],
    *,
    reward_mode: str,
    n_steps: int,
    prompts_per_step: int = 4,
    group_size: int = 4,
    lr: float = 3.2e-5,
    beta_kl: float = 0.06,
    clip_eps: float = 0.20,
    seed: int = 71241,
) -> dict:
    """Memory-safe multi-prompt batched GRPO (`P x G` rollouts/step) with 28-MB reference-adapter swapping & Null-Space lock."""
    params = configure_active_slots(
        wrapped,
        hum_enabled=True,
        cap_enabled=True,
        cap_proj_mode="true_nullspace",
        train_slots=("hum", "cap"),
    )
    hum_params = []
    cap_params = []
    for mod in wrapped.values():
        hum_params.extend([mod.adapters["hum"].lora_A, mod.adapters["hum"].lora_B])
        cap_params.extend([mod.adapters["cap"].lora_A, mod.adapters["cap"].lora_B])
    ref_tensors = snapshot_active_lora_tensors(wrapped)
    optimizer = torch.optim.AdamW(
        [
            {"params": hum_params, "lr": lr * 0.30},
            {"params": cap_params, "lr": lr},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )

    rng = random.Random(seed)
    pool = list(rl_prompts)
    rng.shuffle(pool)
    reward_trace = []
    kl_trace = []
    nonzero_groups = 0
    total_groups = 0
    t0 = time.perf_counter()
    peak_gib = mem_used_gib()
    eos_ids = resolve_eos_token_ids(model, tokenizer)
    eos_set = set(eos_ids)
    stop_strings = None if spec["use_chat_template"] else ["\n\n###", "### Task:", "### Question:", "### Structured"]

    p_cursor = 0
    for step in range(n_steps):
        batch_items = []
        batch_p_ids = []
        for _ in range(prompts_per_step):
            it = pool[p_cursor % len(pool)]
            p_cursor += 1
            if p_cursor % len(pool) == 0:
                rng.shuffle(pool)
            p_text = format_prompt_for_engine(tokenizer, spec, it["prompt"], is_raw_untrained_base=False)
            p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
            if len(p_ids) > 1024:
                p_ids = p_ids[:512] + p_ids[-512:]
            batch_items.append(it)
            batch_p_ids.append(p_ids)

        max_p_len = max(len(x) for x in batch_p_ids)
        max_new = 224 if any(it["task_type"] != "quant_qa" for it in batch_items) else 96

        # 1. Sample P * G rollouts in ONE left-padded GPU batch (<=16 tokens/step -> fast FP8 bmm path!)
        rows_ids = []
        rows_mask = []
        for p_ids in batch_p_ids:
            pad_n = max_p_len - len(p_ids)
            padded_row = [tokenizer.pad_token_id] * pad_n + p_ids
            mask_row = [0] * pad_n + [1] * len(p_ids)
            for _ in range(group_size):
                rows_ids.append(padded_row)
                rows_mask.append(mask_row)

        inp_batch = torch.tensor(rows_ids, dtype=torch.long, device="cuda:0")
        attn_mask = torch.tensor(rows_mask, dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            torch.manual_seed(seed + step * 31)
            gen_kwargs = dict(
                input_ids=inp_batch,
                attention_mask=attn_mask,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.78,
                top_p=0.92,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                use_cache=True,
                disable_compile=True,
            )
            if stop_strings:
                gen_kwargs["stop_strings"] = stop_strings
                gen_kwargs["tokenizer"] = tokenizer
            gen_out = model.generate(**gen_kwargs)

        valid_rollouts = []  # list of (full_ids_list, prompt_len, advantage)
        for p_idx, (it, p_ids) in enumerate(zip(batch_items, batch_p_ids)):
            total_groups += 1
            grp_seqs = []
            grp_rews = []
            for g in range(group_size):
                r_idx = p_idx * group_size + g
                resp_ids = gen_out[r_idx, max_p_len:].tolist()
                trimmed = []
                for tid in resp_ids:
                    if tid in eos_set:
                        trimmed.append(tid)
                        break
                    if tid == tokenizer.pad_token_id and trimmed:
                        break
                    trimmed.append(tid)
                if len(trimmed) < 3:
                    trimmed = resp_ids[: max(3, min(16, len(resp_ids)))]
                txt = tokenizer.decode(trimmed, skip_special_tokens=True)
                txt = re.sub(r"<think>.*?(?:</think>|$)", "", txt, flags=re.I | re.S).strip()
                if stop_strings:
                    for ss in stop_strings:
                        if ss in txt:
                            txt = txt.split(ss, 1)[0]
                    trimmed = tokenizer(txt, add_special_tokens=False)["input_ids"]
                    if not trimmed:
                        trimmed = [eos_ids[0]]
                rew = compute_verifiable_grpo_reward(it, txt, reward_mode=reward_mode)
                grp_seqs.append(p_ids + trimmed)
                grp_rews.append(rew)

            rew_arr = np.array(grp_rews, dtype=np.float64)
            reward_trace.append(float(rew_arr.mean()))
            std_r = float(rew_arr.std())
            if std_r < 1e-5:
                continue
            nonzero_groups += 1
            advs = ((rew_arr - rew_arr.mean()) / (std_r + 1e-4)).tolist()
            for seq_ids, adv in zip(grp_seqs, advs):
                valid_rollouts.append((seq_ids, len(p_ids), float(adv)))

        del inp_batch, attn_mask, gen_out
        if not valid_rollouts:
            continue

        # 2. Compute old policy & frozen reference token log-probs under @torch.no_grad() (single swap pair!)
        full_tensors = [torch.tensor([seq], dtype=torch.long, device="cuda:0") for seq, _, _ in valid_rollouts]
        p_lens = [plen for _, plen, _ in valid_rollouts]
        adv_list = [adv for _, _, adv in valid_rollouts]
        with torch.no_grad():
            old_lps = [sequence_token_logprobs(model, ft, pl).detach() for ft, pl in zip(full_tensors, p_lens)]
            swap_lora_tensors_inplace(wrapped, ref_tensors)
            ref_lps = [sequence_token_logprobs(model, ft, pl).detach() for ft, pl in zip(full_tensors, p_lens)]
            swap_lora_tensors_inplace(wrapped, ref_tensors)

        # 3. Clipped GRPO update with non-negative Schulman KL penalty
        optimizer.zero_grad(set_to_none=True)
        step_kls = []
        n_val = len(valid_rollouts)
        model.train()  # Activates selective gradient checkpointing on active layers 16..39
        try:
            for idx_r in range(n_val):
                cur_lp = sequence_token_logprobs(model, full_tensors[idx_r], p_lens[idx_r])
                old_lp = old_lps[idx_r]
                ref_lp = ref_lps[idx_r]
                ratio = torch.exp((cur_lp - old_lp).clamp(-8.0, 8.0))
                adv = adv_list[idx_r]
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
                pg_obj = torch.minimum(surr1, surr2)

                log_ref_ratio = (ref_lp - cur_lp).clamp(-8.0, 8.0)
                kl_tok = torch.exp(log_ref_ratio) - log_ref_ratio - 1.0
                loss_g = (-(pg_obj - beta_kl * kl_tok).mean()) / n_val
                if torch.isfinite(loss_g):
                    loss_g.backward()
                    step_kls.append(float(kl_tok.detach().mean().item()))
                del cur_lp, loss_g
        finally:
            model.eval()

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        if step_kls:
            kl_trace.append(float(np.mean(step_kls)))

        del full_tensors, old_lps, ref_lps
        if (step + 1) % 3 == 0 or step == n_steps - 1:
            gc.collect()
            torch.cuda.empty_cache()
            peak_gib = max(peak_gib, mem_used_gib())

    optimizer.zero_grad(set_to_none=True)
    del optimizer, ref_tensors
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "reward_mode": reward_mode,
        "steps": n_steps,
        "prompts_per_step": prompts_per_step,
        "total_prompt_groups": total_groups,
        "group_size": group_size,
        "nonzero_variance_groups": nonzero_groups,
        "reward_first10_mean": round(float(np.mean(reward_trace[:10])), 4) if reward_trace else None,
        "reward_last10_mean": round(float(np.mean(reward_trace[-10:])), 4) if reward_trace else None,
        "mean_kl": round(float(np.mean(kl_trace)), 5) if kl_trace else 0.0,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "peak_mem_gib": peak_gib,
    }


@torch.no_grad()
def generate_batched_safe(
    model,
    tokenizer,
    prompts: list[str],
    *,
    max_new_tokens: int,
    max_batch_tokens: int = 14336,
    max_batch_size: int = 16,
    stop_strings: list[str] | None = None,
) -> list[str]:
    """Length-sorted, padding-waste-capped, OOM-resilient greedy generation on GB10 unified memory."""
    if not prompts:
        return []
    tok_lists = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    lengths = [len(x) for x in tok_lists]
    order = sorted(range(len(prompts)), key=lengths.__getitem__)
    outputs = [""] * len(prompts)
    eos_ids = resolve_eos_token_ids(model, tokenizer)

    cursor = 0
    cur_cap = max_batch_size
    while cursor < len(order):
        chunk_ord = order[cursor : cursor + cur_cap]
        while len(chunk_ord) > 1 and (
            sum(lengths[chunk_ord[-1]] - lengths[i] for i in chunk_ord) * 16 >= len(chunk_ord) * lengths[chunk_ord[-1]]
            or len(chunk_ord) * (lengths[chunk_ord[-1]] + max_new_tokens) > max_batch_tokens
        ):
            chunk_ord = chunk_ord[:-1]

        width = lengths[chunk_ord[-1]]
        padded = [width - lengths[i] for i in chunk_ord]
        try:
            inp_ids = torch.tensor(
                [[tokenizer.pad_token_id] * n + tok_lists[i] for i, n in zip(chunk_ord, padded)],
                dtype=torch.long,
                device="cuda:0",
            )
            attn_mask = torch.tensor(
                [[0] * n + [1] * lengths[i] for i, n in zip(chunk_ord, padded)],
                dtype=torch.long,
                device="cuda:0",
            )
            gen_kwargs = dict(
                input_ids=inp_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids,
                use_cache=True,
                disable_compile=True,
                logits_to_keep=1,
            )
            if stop_strings:
                gen_kwargs["stop_strings"] = stop_strings
                gen_kwargs["tokenizer"] = tokenizer
            try:
                gen = model.generate(**gen_kwargs)
            except TypeError:
                gen_kwargs.pop("logits_to_keep", None)
                gen = model.generate(**gen_kwargs)
        except RuntimeError as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                raise
            if len(chunk_ord) == 1:
                raise
            cur_cap = max(1, len(chunk_ord) // 2)
            gc.collect()
            torch.cuda.empty_cache()
            continue

        for row_idx, orig_i in enumerate(chunk_ord):
            txt = tokenizer.decode(gen[row_idx, width:], skip_special_tokens=True)
            txt = re.sub(r"<think>.*?(?:</think>|$)", "", txt, flags=re.I | re.S).strip()
            if stop_strings:
                for ss in stop_strings:
                    if ss in txt:
                        txt = txt.split(ss, 1)[0].strip()
            outputs[orig_i] = txt

        del inp_ids, attn_mask, gen
        cursor += len(chunk_ord)
        if width >= 1024 or cursor % 16 == 0:
            gc.collect()
            torch.cuda.empty_cache()

    gc.collect()
    torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return outputs


def evaluate_arm(
    model,
    tokenizer,
    spec: dict,
    arm_name: str,
    *,
    is_raw_untrained_base: bool,
    f2d_test: list[dict],
    in_qa_test: list[dict],
    ood_qa_test: list[dict],
    quad_test: list[dict],
    quad_templates: dict,
    quad_domain_sds: dict,
    out_path: Path,
) -> dict:
    if out_path.exists():
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        if saved.get("status") == "COMPLETE" and saved.get("arm") == arm_name:
            return saved["summary"]

    t0 = time.perf_counter()
    reader, stage1_scoring = get_wmbe_and_stage1_scorers()
    stop_strings = ["\n\n###", "### Structured", "### Task:", "### Question:", "### Document"] if not spec["use_chat_template"] else None

    # 1. Evaluate Fact-to-Discourse scientific benchmark
    f2d_prompts = [
        format_prompt_for_engine(
            tokenizer,
            spec,
            r["instruct_prompt"],
            is_raw_untrained_base=is_raw_untrained_base,
            raw_base_fallback=r.get("base_2shot_prompt"),
        )
        for r in f2d_test
    ]
    f2d_texts = generate_batched_safe(model, tokenizer, f2d_prompts, max_new_tokens=264, max_batch_size=16, stop_strings=stop_strings)

    f2d_rows = []
    for r, txt in zip(f2d_test, f2d_texts):
        disc_m = discourse_and_cadence_components(txt)
        anchors = r["ledger"].get("required_anchors", [])
        rec = anchor_recall_exact(txt, anchors)
        loop = has_degenerative_repetition(txt)
        f2d_rows.append({
            "id": r["id"],
            "paper_id": r["paper_id"],
            "discipline": r["discipline"],
            "generated_clean_text": txt,
            "wmbe_v1_clarity_score": disc_m["wmbe_clarity"],
            "dag_sink_grounding": disc_m["dag_sink"],
            "sent_len_iqr": disc_m["sent_len_iqr"],
            "hollow_tail": disc_m["hollow_cliche"],
            "degen_loop": loop,
            "ledger_anchor_recall": rec,
        })

    # 2. Evaluate In-Distribution + Out-of-Distribution Quantitative Reasoning MCQ Suites
    def eval_qa_suite(suite: list[dict]) -> tuple[list[dict], float, float]:
        q_prompts = []
        for it in suite:
            if "prompt" in it:
                raw_q = it["prompt"]
            else:
                ch = "\n".join(f"{L}. {v}" for L, v in zip("ABCD", it["options"]))
                raw_q = f"{it['question']}\n{ch}\nExplain your calculation in a sentence. Then on a new line write Final: followed by one option letter (A, B, C, or D)."
            raw_fb = f"### Question:\n{raw_q}\n\n### Solution:\nMultiplying 10 by 4 gives 40.\nFinal: B\n\n### Question:\n{raw_q}\n\n### Solution:\n"
            q_prompts.append(format_prompt_for_engine(tokenizer, spec, raw_q, is_raw_untrained_base=is_raw_untrained_base, raw_base_fallback=raw_fb))
        q_outs = generate_batched_safe(model, tokenizer, q_prompts, max_new_tokens=96, max_batch_size=20, stop_strings=stop_strings)
        q_rows = []
        for it, ans_txt in zip(suite, q_outs):
            pred = parse_mcq_prediction(ans_txt)
            q_rows.append({
                "id": it["id"],
                "answer": it["answer"],
                "predicted": pred,
                "correct": pred == it["answer"],
                "raw_text": ans_txt,
            })
        acc = float(np.mean([x["correct"] for x in q_rows])) if q_rows else 0.0
        parsed = float(np.mean([x["predicted"] is not None for x in q_rows])) if q_rows else 0.0
        return q_rows, acc, parsed

    in_qa_rows, in_qa_acc, in_qa_parsed = eval_qa_suite(in_qa_test)
    ood_qa_rows, ood_qa_acc, ood_qa_parsed = eval_qa_suite(ood_qa_test)

    # 3. Evaluate Quad-Domain Long-Form Summarization Benchmark (1.1k-6.7k prompt tokens, 440 new tokens)
    quad_prompts = []
    for it in quad_test:
        raw_qp = quad_templates[it["domain"]].format(source_text=it["source_text"])
        raw_qfb = f"### Document Summarization Task:\n{raw_qp}\n\n### Summary:\n"
        quad_prompts.append(format_prompt_for_engine(tokenizer, spec, raw_qp, is_raw_untrained_base=is_raw_untrained_base, raw_base_fallback=raw_qfb))
    quad_outs = generate_batched_safe(model, tokenizer, quad_prompts, max_new_tokens=420, max_batch_tokens=6400, max_batch_size=2, stop_strings=stop_strings)

    quad_rows = []
    for it, qtxt in zip(quad_test, quad_outs):
        dom = it["domain"]
        sc = stage1_scoring.score_source_and_summary(it, qtxt, domain_source_sds=quad_domain_sds.get(dom))
        quad_rows.append({
            "item_id": it["item_id"],
            "domain": dom,
            "source_sha256": it["source_sha256"],
            "clean_text": sc["clean_text"],
            "wmbe_v1_clarity_score": float(sc["candidate_metrics"]["wmbe_v1_clarity_score"]),
            "dag_sink_grounding": float(sc["candidate_metrics"]["dag_sink_grounding"]),
            "sent_len_iqr": float(sc["candidate_metrics"]["sent_len_iqr"]),
            "hollow_tail": bool(sc["candidate_metrics"]["hollow_tail"]) or has_stock_hollow_cliche(sc["clean_text"]),
            "degen_loop": has_degenerative_repetition(sc["clean_text"]),
            "candidate_num_precision": float(sc["candidate_num_precision"]),
            "ledger_recall_qty": float(sc["ledger_recall_qty"]),
            "polarity_veto": bool(sc["polarity_veto"]),
            "scale_mismatch_veto": bool(sc["scale_mismatch_veto"]),
            "tier2_paradox": bool(sc["tier2_paradox"]),
        })

    summary = {
        "arm": arm_name,
        "n_f2d": len(f2d_rows),
        "f2d_recall_mean": round(float(np.mean([r["ledger_anchor_recall"] for r in f2d_rows])), 4),
        "f2d_wmbe_mean": round(float(np.mean([r["wmbe_v1_clarity_score"] for r in f2d_rows])), 4),
        "f2d_dag_sink_mean": round(float(np.mean([r["dag_sink_grounding"] for r in f2d_rows])), 4),
        "f2d_iqr_mean": round(float(np.mean([r["sent_len_iqr"] for r in f2d_rows])), 3),
        "f2d_hollow_rate": round(float(np.mean([float(r["hollow_tail"]) for r in f2d_rows])), 4),
        "f2d_loop_rate": round(float(np.mean([float(r["degen_loop"]) for r in f2d_rows])), 4),
        "in_qa_acc": round(in_qa_acc, 4),
        "in_qa_parsed": round(in_qa_parsed, 4),
        "ood_qa_acc": round(ood_qa_acc, 4),
        "ood_qa_parsed": round(ood_qa_parsed, 4),
        "combined_qa_acc": round(0.5 * (in_qa_acc + ood_qa_acc), 4),
        "n_quad": len(quad_rows),
        "quad_wmbe_mean": round(float(np.mean([r["wmbe_v1_clarity_score"] for r in quad_rows])), 4),
        "quad_dag_sink_mean": round(float(np.mean([r["dag_sink_grounding"] for r in quad_rows])), 4),
        "quad_iqr_mean": round(float(np.mean([r["sent_len_iqr"] for r in quad_rows])), 3),
        "quad_num_precision_mean": round(float(np.mean([r["candidate_num_precision"] for r in quad_rows])), 4),
        "quad_qty_recall_mean": round(float(np.mean([r["ledger_recall_qty"] for r in quad_rows])), 4),
        "quad_polarity_veto_rate": round(float(np.mean([float(r["polarity_veto"]) for r in quad_rows])), 4),
        "quad_tier2_paradox_rate": round(float(np.mean([float(r["tier2_paradox"]) for r in quad_rows])), 4),
        "eval_seconds": round(time.perf_counter() - t0, 2),
    }

    atomic_write_json(out_path, {
        "status": "COMPLETE",
        "arm": arm_name,
        "summary": summary,
        "f2d_paragraphs": f2d_rows,
        "in_qa": in_qa_rows,
        "ood_qa": ood_qa_rows,
        "quad_summaries": quad_rows,
    })
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["engine_b_qwen4", "engine_a_qwen35_base"], required=True)
    ap.add_argument("--mode", choices=["smoke", "full"], required=True)
    args = ap.parse_args()

    out_dir = EXP15_ROOT / "results_spark" / args.mode / args.engine
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    receipt_path = out_dir / f"ENGINE_COMPLETE_RECEIPT_{args.engine}_{args.mode}.json"
    if receipt_path.exists():
        rec = json.loads(receipt_path.read_text(encoding="utf-8"))
        if rec.get("status") == "COMPLETE":
            print(f"Already COMPLETE: {receipt_path}")
            return

    print(f"[{args.engine} | {args.mode}] Building/verifying disjoint mixtures...", flush=True)
    mixtures = build_mixtures(args.mode)

    # Load frozen evaluation benchmarks
    f2d_doc = json.loads(F2D_BENCH_PATH.read_text(encoding="utf-8"))
    quad_doc = json.loads(QUAD_BENCH_PATH.read_text(encoding="utf-8"))
    _, stage1_scoring = get_wmbe_and_stage1_scorers()

    pilot_by_dom = {}
    for it in quad_doc["items"]:
        if it["split"] == "pilot_test":
            pilot_by_dom.setdefault(it["domain"], []).append(it)
    quad_domain_sds = {dom: stage1_scoring.domain_source_sds(rows) for dom, rows in pilot_by_dom.items()}

    if args.mode == "smoke":
        f2d_eval = f2d_doc["test"][:4]
        in_qa_eval = f2d_doc["qa"][:8]
        ood_qa_eval = mixtures["ood_qa_test"][:8]
        quad_eval = [rows[0] for _, rows in sorted(pilot_by_dom.items())]
        sft_hum_steps, sft_cap_steps, grpo_steps = 4, 4, 2
    else:
        f2d_eval = f2d_doc["test"]  # All 160 unseen papers!
        in_qa_eval = f2d_doc["qa"]  # All 100 in-dist QA!
        ood_qa_eval = mixtures["ood_qa_test"]  # All 100 OOD multi-domain QA!
        # Stratified 48 unseen pilot_test quad-domain documents (12 per domain across Medical, Legal, FinAcc, SciWrite)
        quad_eval = [it for _, rows in sorted(pilot_by_dom.items()) for it in rows[:12]]
        sft_hum_steps, sft_cap_steps, grpo_steps = 72, 72, 10

    print(f"[{args.engine} | {args.mode}] Loading 35B-A3B UMA backbone (mem_used={mem_used_gib()} GiB)...", flush=True)
    model, tokenizer, spec = load_trainable_uma_backbone(args.engine)
    print(f"[{args.engine} | {args.mode}] Backbone loaded (mem_used={mem_used_gib()} GiB). Injecting NS-LoRA...", flush=True)

    wrapped = inject_ns_lora(model, start_layer_frac=spec["active_start_layer_frac"], rank=16, alpha=32.0)
    enable_selective_checkpointing(model, start_layer_frac=spec["active_start_layer_frac"])

    # 0. Evaluate M0_Frozen_Baseline BEFORE enabling any adapters
    configure_active_slots(wrapped, hum_enabled=False, cap_enabled=False, train_slots=())
    print(f"[{args.engine} | {args.mode}] Evaluating M0_Frozen_Baseline...", flush=True)
    m0_sum = evaluate_arm(
        model, tokenizer, spec, "M0_Frozen_Baseline",
        is_raw_untrained_base=spec["is_base"],
        f2d_test=f2d_eval, in_qa_test=in_qa_eval, ood_qa_test=ood_qa_eval,
        quad_test=quad_eval, quad_templates=quad_doc["generation_prompt_template"],
        quad_domain_sds=quad_domain_sds, out_path=out_dir / "M0_Frozen_Baseline.json",
    )
    print(f"  M0 summary: {m0_sum}", flush=True)

    # 1. Extract & verify frozen rank-8 period-boundary discourse subspaces U_8
    print(f"[{args.engine} | {args.mode}] Extracting rank-8 period discourse subspaces...", flush=True)
    sub_summary = extract_and_attach_period_subspaces(
        model, tokenizer, wrapped,
        mixtures["subspace_human_texts"], mixtures["subspace_synth_texts"],
        k_rank=8, save_path=ckpt_dir / "period_subspaces_k8.pt",
    )
    orth_check = verify_nullspace_orthogonality(wrapped)
    print(f"  Subspace summary: {sub_summary} | Orthogonality check: {orth_check}", flush=True)
    assert orth_check["max_float32_subspace_inner_product"] < 1e-4, f"Null-space leak detected: {orth_check}"

    # 2. Train Stage-1A Expository Base Adapters: SFT_HumBase & SFT_SynBase
    train_logs = {}

    hum_base_ckpt = ckpt_dir / "stage1a_hum_base.pt"
    if hum_base_ckpt.exists():
        train_logs["stage1a_hum_base"] = load_adapter_state(wrapped, hum_base_ckpt)
    else:
        reset_all_slots(wrapped, seed_offset=10)
        print(f"[{args.engine} | {args.mode}] Training Stage-1A Authentic Human Expository Base...", flush=True)
        h_log = run_sft_stage(
            model, tokenizer, spec, wrapped, mixtures["channel_h_human"],
            hum_enabled=True, cap_enabled=False, cap_proj_mode="none", train_slots=("hum",),
            n_steps=sft_hum_steps, grad_accum=4, lr=1.6e-4, seed=71241,
        )
        save_adapter_state(wrapped, hum_base_ckpt, h_log)
        train_logs["stage1a_hum_base"] = h_log

    syn_base_ckpt = ckpt_dir / "stage1a_syn_base.pt"
    if not syn_base_ckpt.exists():
        reset_all_slots(wrapped, seed_offset=20)
        print(f"[{args.engine} | {args.mode}] Training Stage-1A Synthetic Expository Control Base...", flush=True)
        s_log = run_sft_stage(
            model, tokenizer, spec, wrapped, mixtures["channel_h_synth"],
            hum_enabled=True, cap_enabled=False, cap_proj_mode="none", train_slots=("hum",),
            n_steps=sft_hum_steps, grad_accum=4, lr=1.6e-4, seed=72241,
        )
        save_adapter_state(wrapped, syn_base_ckpt, s_log)
        train_logs["stage1a_syn_base"] = s_log
    else:
        train_logs["stage1a_syn_base"] = torch.load(syn_base_ckpt, map_location="cpu", weights_only=False)["metadata"]

    # Build Stage-1B Capability + Structured Ledger Training Mixture (75% QuantQA + 25% Expository/Ledger Replay)
    cap_mix_for_syn = mixtures["channel_c_cap"] + mixtures["channel_h_synth"][: max(4, len(mixtures["channel_c_cap"]) // 3)]
    cap_mix_for_hum = mixtures["channel_c_cap"] + mixtures["channel_h_human"][: max(4, len(mixtures["channel_c_cap"]) // 3)]

    sft_arms = [
        ("M1_SynthSFT_Unconstrained", syn_base_ckpt, cap_mix_for_syn, "none", 101),
        ("M2_SynthSFT_NullSpace", syn_base_ckpt, cap_mix_for_syn, "true_nullspace", 102),
        ("M3_HumanSFT_Unconstrained", hum_base_ckpt, cap_mix_for_hum, "none", 103),
        ("M4_HumanSFT_RandomNullSpace", hum_base_ckpt, cap_mix_for_hum, "random_nullspace", 104),
        ("M5_NS_HSFT", hum_base_ckpt, cap_mix_for_hum, "true_nullspace", 105),
    ]
    if args.mode == "smoke":
        # In smoke mode, run M3 (unconstrained control) and M5 (NS-HSFT) to verify full pipeline fast
        sft_arms = [a for a in sft_arms if a[0] in ("M3_HumanSFT_Unconstrained", "M5_NS_HSFT")]

    arm_summaries = {"M0_Frozen_Baseline": m0_sum}

    for arm_name, base_ckpt, cmix, pmode, s_off in sft_arms:
        arm_ckpt = ckpt_dir / f"{arm_name}.pt"
        if arm_ckpt.exists():
            train_logs[arm_name] = load_adapter_state(wrapped, arm_ckpt)
        else:
            load_adapter_state(wrapped, base_ckpt)
            # Reset only cap slot cleanly
            for idx, mod in enumerate(wrapped.values()):
                mod.adapters["cap"].reset_parameters(seed=85000 + s_off * 100 + idx)
            print(f"[{args.engine} | {args.mode}] Training {arm_name} (proj_mode={pmode})...", flush=True)
            alog = run_sft_stage(
                model, tokenizer, spec, wrapped, cmix,
                hum_enabled=True, cap_enabled=True, cap_proj_mode=pmode, train_slots=("cap",),
                n_steps=sft_cap_steps, grad_accum=4, lr=1.5e-4, seed=71241 + s_off,
            )
            save_adapter_state(wrapped, arm_ckpt, alog)
            train_logs[arm_name] = alog

        configure_active_slots(wrapped, hum_enabled=True, cap_enabled=True, cap_proj_mode=pmode, train_slots=())
        print(f"[{args.engine} | {args.mode}] Evaluating {arm_name}...", flush=True)
        asum = evaluate_arm(
            model, tokenizer, spec, arm_name,
            is_raw_untrained_base=False,
            f2d_test=f2d_eval, in_qa_test=in_qa_eval, ood_qa_test=ood_qa_eval,
            quad_test=quad_eval, quad_templates=quad_doc["generation_prompt_template"],
            quad_domain_sds=quad_domain_sds, out_path=out_dir / f"{arm_name}.json",
        )
        arm_summaries[arm_name] = asum
        print(f"  {arm_name} summary: {asum}", flush=True)

    # 3. Stage-2 Verifiable GRPO Arms starting from M5_NS_HSFT
    m5_ckpt = ckpt_dir / "M5_NS_HSFT.pt"
    grpo_arms = [
        ("M6_NS_HSFT_CapOnly_GRPO", "cap_only", 201),
        ("M7_NS_HSFT_MDV_GRPO", "mdv_full", 202),
    ]
    if args.mode == "smoke":
        grpo_arms = [grpo_arms[1]]

    for arm_name, rmode, s_off in grpo_arms:
        arm_ckpt = ckpt_dir / f"{arm_name}.pt"
        if arm_ckpt.exists():
            train_logs[arm_name] = load_adapter_state(wrapped, arm_ckpt)
        else:
            load_adapter_state(wrapped, m5_ckpt)
            print(f"[{args.engine} | {args.mode}] Training {arm_name} (reward_mode={rmode})...", flush=True)
            glog = run_grpo_stage(
                model, tokenizer, spec, wrapped, mixtures["rl_prompts"],
                reward_mode=rmode, n_steps=grpo_steps, group_size=4,
                lr=3.2e-5, beta_kl=0.06, seed=71241 + s_off,
            )
            save_adapter_state(wrapped, arm_ckpt, glog)
            train_logs[arm_name] = glog

        configure_active_slots(wrapped, hum_enabled=True, cap_enabled=True, cap_proj_mode="true_nullspace", train_slots=())
        print(f"[{args.engine} | {args.mode}] Evaluating {arm_name}...", flush=True)
        asum = evaluate_arm(
            model, tokenizer, spec, arm_name,
            is_raw_untrained_base=False,
            f2d_test=f2d_eval, in_qa_test=in_qa_eval, ood_qa_test=ood_qa_eval,
            quad_test=quad_eval, quad_templates=quad_doc["generation_prompt_template"],
            quad_domain_sds=quad_domain_sds, out_path=out_dir / f"{arm_name}.json",
        )
        arm_summaries[arm_name] = asum
        print(f"  {arm_name} summary: {asum}", flush=True)

    final_orth = verify_nullspace_orthogonality(wrapped)
    receipt = {
        "status": "COMPLETE",
        "engine": args.engine,
        "repo": spec["repo"],
        "mode": args.mode,
        "subspace_extraction": sub_summary,
        "orthogonality_pre_train": orth_check,
        "orthogonality_post_train": final_orth,
        "train_logs": train_logs,
        "arm_summaries": arm_summaries,
        "final_mem_used_gib": mem_used_gib(),
    }
    atomic_write_json(receipt_path, receipt)
    print(f"[{args.engine} | {args.mode}] ALL ARMS COMPLETE! Receipt written to {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
