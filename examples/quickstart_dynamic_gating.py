"""Mode 3 (< 0.05 s Zero-Reload Dynamic Intent Gating) demo for chengqing198/Qwen4-paper-writing v1.1.0."""
from pathlib import Path
import sys
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ns_lora_runtime import attach_dual_slot_ns_lora, set_hum_scale


def main() -> None:
    repo_id = "chengqing198/Qwen4-paper-writing"
    local_dir = snapshot_download(repo_id, allow_patterns=["adapters/ns_lora_dual_slot/*"])
    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen4-35B-A3B", torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    attach_dual_slot_ns_lora(model, Path(local_dir) / "adapters" / "ns_lora_dual_slot", alpha_hum=1.0, alpha_cap=1.0)

    for alpha_hum, task_prompt in [
        (1.0, "Draft a rigorous Results paragraph reporting how joint bilingual period-boundary null-space projection preserves both English and Mandarin human discourse cadence."),
        (0.0, "Write a Python function `longest_increasing_path(matrix)` using memoized DFS."),
    ]:
        set_hum_scale(model, alpha_hum=alpha_hum)
        msgs = [{"role": "user", "content": task_prompt}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tokenizer(text, return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=384, do_sample=False)
        print(f"=== alpha_hum={alpha_hum} ===")
        print(tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
