"""Quickstart EN/ZH inference for chengqing198/Qwen4-paper-writing v1.1.0 (Mode 1 Full BF16 & Mode 2 Lightweight PEFT)."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["merged", "peft"], default="merged")
    parser.add_argument(
        "--prompt",
        default="请根据以下给定的题目与核心信息，撰写一篇中文学术散文（约600至900字）。\n\n题目：从相关性到可干预机制：观测数据时代因果推断的边界\n核心信息：样本规模的扩张并不能自动消除内生性与选择偏误；结合领域机理与准实验识别策略，才是支撑稳健科学推论的基石。",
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
    out = model.generate(**inputs, max_new_tokens=640, do_sample=True, temperature=0.72, top_p=0.92)
    print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
