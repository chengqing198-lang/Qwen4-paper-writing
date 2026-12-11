"""Quickstart inference for chengqing198/Qwen4-paper-writing (Mode 1 Full BF16 & Mode 2 Lightweight PEFT)."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["merged", "peft"], default="merged")
    parser.add_argument(
        "--prompt",
        default="Write a concise academic paragraph explaining why preserving working-memory bridging readability matters during post-training.",
    )
    args = parser.parse_args()

    repo_id = "chengqing198/Qwen4-paper-writing"
    tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)

    if args.mode == "merged":
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    else:
        from peft import PeftModel
        base = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen4-35B-A3B", torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        model = PeftModel.from_pretrained(base, repo_id, subfolder="adapters/peft_r32")

    messages = [{"role": "user", "content": args.prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
