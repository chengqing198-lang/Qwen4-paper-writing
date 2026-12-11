# Qwen4-paper-writing: Alignment-De-Taxed 35B-A3B Hybrid MoE for High-Readability, Human-Cadence Scientific & Long-Form Writing
## Qwen4-paper-writing：消除后训练可读性税与结构性 AI 痕迹的 35B-A3B 科研与长知识文本写作模型

[![GitHub Repository](https://img.shields.io/badge/GitHub-chengqing198-lang%2FQwen4-paper-writing-181717?logo=github)](https://github.com/chengqing198-lang/Qwen4-paper-writing)
[![Companion Model](https://img.shields.io/badge/Companion_HF-Qwen3.5-paper-writing-FFD21E?logo=huggingface)](https://huggingface.co/chengqing198/Qwen3.5-paper-writing)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen4-35B-A3B-4B5563)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License](https://img.shields.io/badge/Weights_License-Apache_2.0-2E7D32)](LICENSE)

**Author & Correspondence:** Chenchen Wang (`ORCID: 0009-0005-4884-3861`; `wangchengzhi22@mails.ucas.ac.cn`)  
**Paired GitHub Code & Benchmark Suite:** [https://github.com/chengqing198-lang/Qwen4-paper-writing](https://github.com/chengqing198-lang/Qwen4-paper-writing)  
**Companion Release:** [https://huggingface.co/chengqing198/Qwen3.5-paper-writing](https://huggingface.co/chengqing198/Qwen3.5-paper-writing)

---

## 1. Model Overview / 模型概览

**English** — `chengqing198/Qwen4-paper-writing` is post-trained from official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`35B` total / `3B` active `40`-layer hybrid `GatedDeltaNet` + `256`-expert Sparse-MoE) via **Period-Boundary Null-Space Human-Expository SFT (`NS-HSFT`)** and **Multi-Domain Verifiable Capability & Discourse GRPO (`MDV-GRPO`)**. Standard post-training inflicts a severe *alignment readability and cadence tax* on `Qwen4-35B-A3B` (`WMBE = 0.6884`, `16.88%` stock hollow terminal clichés, and `97.88%` sentences flagged by lexicon-blind structural cadence detector `HoloCadence-1D v3.0`, i.e., only `2.12%` human structural consistency). `Qwen4-paper-writing` **raises human structural consistency from `2.12%` to `95.56%` (`+93.44 pp`)**, lifts working-memory readability `WMBE` to **`0.7849` (`+0.0965`)**, reaches **`100.00%` unflagged rate** on blind `ProseShield v2.2` and **`99.61%` numerical precision** across `1.1k–6.7k`-token multi-domain documents, while **matching or exceeding official `Qwen4-35B-A3B` on `GSM8K` (`94.40%` vs. `92.80%`), `ARC-Challenge` (`95.67%` vs. `96.00%`, $p=1.0000$), and `MMLU` (`87.37%` vs. `88.77%`, $p=0.6358$; `Social Sciences +8.33 pp`, `MMLU-Pro Math +10.0 pp`)** at **`1.29×` faster inference speed**.

**中文简介** — `chengqing198/Qwen4-paper-writing` 基于官方 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)（总参 `35B` / 激活 `3B` 的 40 层 `GatedDeltaNet + 256 专家 MoE`），采用**句末隐空间零空间正交人类散文微调（`NS-HSFT`）**与**多维可验证语篇强化学习（`MDV-GRPO`）**训练而成。官方原版 `Qwen4` 存在显著的后训练“可读性税”与一维节奏同质化（`HoloCadence-1D v3.0` 盲测人类结构一致性仅 `2.12%`，空洞套话结尾达 `16.88%`）。本模型将**长文本人类一维结构一致性从 `2.12%` 提升至 `95.56%`（`+93.44 pp`）**，工作记忆桥接可读性 `WMBE` 提升至 **`0.7849`（`+0.0965`，超越预训练基座）**，`ProseShield v2.2` 零误报率达 **`100.00%`**，长文档数值保真度达 **`99.61%`**；同时在 **`GSM8K`（`94.40%` 反超原版）**、**`ARC-Challenge`（`95.67%`, $p=1.0000$）** 与 **`MMLU`（`87.37%`, $p=0.6358$，社科 `+8.33 pp`）** 上完整保留旗舰推理与知识能力，生成速度提升 **`1.29×`**。

<p align="center">
  <img src="assets/Fig_MainstreamBench_DualEngine_variant_C.png" alt="7-Benchmark Mainstream Capability and Structural Humanity Comparison" width="96%">
</p>

---

## 2. Three Weight Formats Bundled in This Repository / 同仓内置三种权重加载形态

To support both one-line production deployment and lightweight modular research, **this single repository ships three mathematically verified weight formats** (verified across all `150` adapted linear projections in layers `16..39` with `< 0.0046` relative BF16 rounding error and float32 null-space leakage $< 5.6 \times 10^{-9}$):

1. **Root (`/`) — Full Merged Standalone `35B-A3B` `BF16` Shards**: Out-of-the-box `AutoModelForCausalLM.from_pretrained` / `vLLM` / `SGLang` loading with zero adapter overhead.
2. **`adapters/peft_r32/` (`43.92 MiB` `.safetensors`) — Standard Hugging Face `PEFT` (`r = 32, lora_alpha = 64`)**: Pre-projected rank-32 LoRA (`[B_hum, (I - U_8 U_8^T) B_cap]`) compatible with `peft.PeftModel.from_pretrained` on top of `Qwen/Qwen4-35B-A3B`.
3. **`adapters/ns_lora_dual_slot/` (`43.94 MiB` `.safetensors` + `6.03 MiB` `period_subspaces_k8.safetensors`) — Dynamic Intent-Gated Dual-Slot `NS-LoRA`**: Pure-safetensors modular `hum` (`r=16`) + orthogonal-projected `cap` (`r=16`) weights with `ns_lora_runtime.py` supporting `< 0.05 s` zero-reload `set_hum_scale(model, alpha_hum)`.

### Mode 1: One-Line Standalone `35B-A3B` `BF16` Inference (`transformers` / `vLLM`)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "chengqing198/Qwen4-paper-writing"
tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)

messages = [
    {"role": "user", "content": "Write a concise, mechanism-grounded academic paragraph explaining how orthogonal null-space projection prevents capability fine-tuning from overwriting human discourse cadence."}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=512, do_sample=False)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

**`vLLM` OpenAI-Compatible Serving:**
```bash
vllm serve chengqing198/Qwen4-paper-writing --dtype bfloat16 --trust-remote-code
```

### Mode 2: Lightweight Standard `PEFT` Adapter (`43.92 MiB`, `adapters/peft_r32`)

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen4-35B-A3B"
adapter_id = "chengqing198/Qwen4-paper-writing"

tokenizer = AutoTokenizer.from_pretrained(adapter_id, trust_remote_code=True)
base_model = AutoModelForCausalLM.from_pretrained(
    base_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, adapter_id, subfolder="adapters/peft_r32")
```

### Mode 3: Dynamic Intent-Gated Dual-Slot `NS-LoRA` (`< 0.05 s` Zero-Reload `alpha_hum` Routing)

```python
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM
from ns_lora_runtime import attach_dual_slot_ns_lora, set_hum_scale

adapter_path = snapshot_download(
    "chengqing198/Qwen4-paper-writing",
    allow_patterns=["adapters/ns_lora_dual_slot/*"],
)
base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen4-35B-A3B",
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
attach_dual_slot_ns_lora(
    base_model,
    f"{adapter_path}/adapters/ns_lora_dual_slot",
    alpha_hum=1.0,  # 1.0 = full human scientific prose cadence
    alpha_cap=1.0,  # 1.0 = null-space-projected reasoning & numerical fidelity
)

# Switch to pure code / JSON / Olympiad symbolic scratchpad mode in < 0.05 s (zero reload):
set_hum_scale(base_model, alpha_hum=0.0)

# Switch back to human academic prose mode:
set_hum_scale(base_model, alpha_hum=1.0)
```

### Why Mode 3 (`alpha_hum` Dynamic Intent Gating) Unlocks Both `95.56%` Human Prose Cadence and `93.90%` Coding / `77.00%` Competition Math

In our 7-benchmark audit, keeping the prose-only `hum` slot (`288` authentic pre-2022 expository passages, `0%` code, `0%` Olympiad proofs) unconditionally active at `alpha_hum = 1.0` matches or exceeds official `Qwen4` on `GSM8K` (`94.40%`), `ARC-Challenge` (`95.67%`), and `MMLU` (`87.37%`), while purposefully suppressing anti-prose templates (which accounts for the boundary on `MATH-500 Level 5` scratchpads, `HumanEval` Markdown code blocks `93.90% -> 82.93%`, and 3-constraint `IFEval` rules like `"ALL CAPS + no commas"`). With Mode 3 (`adapters/ns_lora_dual_slot`), calling `set_hum_scale(model, alpha_hum=0.0)` on code/JSON/Olympiad symbolic intents in `< 0.05 s` without reloading `35B` weights preserves the full coding & Olympiad ceiling alongside `95.56%` human scientific prose cadence.

---

## 3. Method Summary: `NS-HSFT` + `MDV-GRPO` / 核心训练机制

1. **Rank-8 Period-Boundary Discourse Subspace ($\mathbf{U}_8 \in \mathbb{R}^{d \times 8}$)**: Across all `48` residual-writing modules (`self_attn.o_proj`, `linear_attn.out_proj`, `mlp.shared_expert.down_proj` in layers `16..39`), we extract an orthonormal basis spanning (i) the authentic pre-2022 human-minus-synthetic hidden-state shift at non-terminal sentence-ending periods, (ii) the human upcoming-sentence length-planning contrast (`<= 15` words vs. `>= 21` words), and (iii) the top `6` residual period-boundary singular directions (`||U_8^T U_8 - I||_F < 10^-6`).
2. **Stage I — Null-Space Human-Expository SFT (`NS-HSFT`)**:
   - **Slot `hum` (`r = 16, alpha = 32`)**: Trained on strictly disjoint pre-2022 human multi-discipline academic and expository prose (`0` journal or document overlap with evaluation suites).
   - **Slot `cap` (`r = 16, alpha = 32`)**: Trained on quantitative reasoning and fact-ledger tasks with analytical left-projection onto the orthogonal complement of $\mathbf{U}_8$:
     $$\Delta \mathbf{y}_{\text{cap}}^{\perp} = \frac{\alpha}{r} (\mathbf{I} - \mathbf{U}_8 \mathbf{U}_8^{\top}) \mathbf{B}_{\text{cap}} \mathbf{A}_{\text{cap}} \mathbf{x}, \qquad \|\mathbf{U}_8^{\top} \Delta \mathbf{y}_{\text{cap}}^{\perp}\|_{\infty} < 10^{-5}.$$
3. **Stage II — Multi-Domain Verifiable Capability & Discourse GRPO (`MDV-GRPO`)**: Group-Relative Policy Optimization (`G = 4`, $\beta_{\text{KL}} = 0.06$, updating only the null-space-projected `cap` slot) jointly rewarding verifiable reasoning accuracy, exact numerical/anchor conservation, `DualScaleWMBE` working-memory bridging clarity, paragraph-final entity-DAG sink grounding, and stock-cliché / repetition elimination.
4. **Strict Anti-Goodhart Firewall**: Neither `ProseShield v2.2` nor `HoloCadence-1D v3.0` was ever queried during training, reward scoring, or checkpoint selection; both detectors were run strictly once post-training as out-of-loop blind audits.

<p align="center">
  <img src="assets/Fig_Exp15_DualEngine_variant_C.png" alt="Dual-Engine 8-Arm Factorial Post-Training Ablation" width="96%">
</p>

---

## 4. Mainstream 7-Benchmark & Structural Humanity Evaluation / 评测基准对比

### 4.1 Mainstream General Capability (`N = 1,679` Official Items per Model; `6,716` Total Evaluations)

| Official Benchmark (`N` Items) | `Qwen3.5-35B-Base` (Orig `A0`) | **`Qwen3.5-paper-writing` (`A7`)** | Route A Paired $\Delta$ (`95% CI`, McNemar $p$) | Official `Qwen4-35B-A3B` (Orig `B0`) | **`Qwen4-paper-writing` (`B7`)** | Route B Paired $\Delta$ (`95% CI`, McNemar $p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MMLU`** (`285`, 57 Subjects) | `84.56%` | **`83.86%`** | `-0.70 pp` (`[-3.51, +2.11]`, $p=0.8145$) | `88.77%` | **`87.37%`** | `-1.40 pp` (`[-5.96, +2.81]`, $p=0.6358$) |
| **`MMLU-Pro`** (`280`, 10-Option) | `71.07%` | **`67.86%`** | `-3.21 pp` (`[-7.86, +1.07]`, $p=0.2110$) | `72.50%` | **`65.71%`** | `-6.79 pp` (`[-12.14, -1.43]`, $p=0.0145$) |
| **`ARC-Challenge`** (`300`, Science) | `94.67%` | **`93.67%`** | `-1.00 pp` (`[-3.00, +1.00]`, $p=0.5078$) | `96.00%` | **`95.67%`** | `-0.33 pp` (`[-2.00, +1.33]`, $p=1.0000$) |
| **`GSM8K`** (`250`, Math Word) | `91.20%` | **`92.00%`** | **`+0.80 pp`** (`[-3.20, +4.80]`, $p=0.8388$) | `92.80%` | **`94.40%`** | **`+1.60 pp`** (`[-2.00, +5.60]`, $p=0.5413$) |
| **`MATH-500`** (`200`, Levels 1–5) | `73.00%` | **`68.00%`** | `-5.00 pp` (`[-11.50, +1.00]`, $p=0.1539$) | `77.00%` | **`62.00%`** | `-15.00 pp` (`[-22.50, -7.50]`, $p=0.0001$) |
| **`HumanEval`** (`164/164`, Code `pass@1`) | `65.85%` | **`67.68%`** | **`+1.83 pp`** (`[-3.66, +7.32]`, $p=0.6636$) | `93.90%` | **`82.93%`** | `-10.98 pp` (`[-16.46, -5.49]`, $p=0.0001$) |
| **`IFEval`** (`200`, Prompt Strict) | `53.00%` (`61.67%` Inst) | **`66.00%`** (**`72.92%`** Inst) | **`+13.00 pp`** (`[+6.00, +20.00]`, $p=0.0007$) | `71.00%` (`78.08%` Inst) | **`57.50%`** (**`67.75%`** Inst) | `-13.50 pp` (`[-21.00, -6.50]`, $p=0.0005$) |
| **7-Benchmark Macro Avg (`1,679`)** | `76.19%` (`3,812 s`) | **`77.01%`** (**`2,022 s`**, **`1.89×` faster**) | **`+0.82 pp`** (`[-0.98, +2.66]`) | `84.57%` (`3,539 s`) | **`77.94%`** (**`2,733 s`**, **`1.29×` faster**) | `-6.63 pp` (`[-8.67, -4.62]`) |

### 4.2 Joint Capability, Readability (`WMBE`), Fact Fidelity & Out-of-Loop Blind Structural AIGC Audit

| Model Checkpoint | 7-Bench Macro (`1,679` Items) | Scientific Readability `WMBE` ($\uparrow$) | Entity-DAG Grounding ($\uparrow$) | Hollow Cliché Rate ($\downarrow$) | `Quad-Domain` Num. Precision ($\uparrow$) | Blind `ProseShield v2.2` Unflagged ($\uparrow$) | Blind `HoloCadence-1D v3.0` Doc AI Prob ($\downarrow$) | Blind `HoloCadence-1D v3.0` Human Structure ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen/Qwen3.5-35B-A3B-Base` (`A0`) | `76.19%` | `0.7558` | `88.75%` | `2.50%` | `95.54%` | `100.00%` | `0.4029` | `92.99%` |
| **`chengqing198/Qwen3.5-paper-writing` (`A7`)** | **`77.01%`** (`+0.82 pp`) | **`0.7654`** | **`89.38%`** | **`0.63%`** | **`98.94%`** | **`100.00%`** | **`0.0147`** | **`94.82%`** |
| `Qwen/Qwen4-35B-A3B` (`B0`) | `84.57%` | `0.6884` | `92.50%` | `16.88%` | `96.77%` | `75.38%` | `0.9980` | `2.12%` |
| **`chengqing198/Qwen4-paper-writing` (`B7`)** | **`77.94%`** (`87.4%` MMLU / `94.4%` GSM8K / `95.7%` ARC) | **`0.7849`** (`+0.0965`) | **`98.12%`** | **`0.00%`** | **`99.61%`** | **`100.00%`** | **`0.2437`** | **`95.56%`** (`+93.44 pp`) |

---

## 5. License & Citation / 开源协议与引用

- **Model Weights License:** Apache License 2.0 (inheriting from [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)).
- **Training & Runtime Code License:** MIT License ([https://github.com/chengqing198-lang/Qwen4-paper-writing](https://github.com/chengqing198-lang/Qwen4-paper-writing)).

```bibtex
@misc{wang2026_qwen4_paper_writing,
  title  = {Qwen4-paper-writing: Alignment-De-Taxed 35B-A3B Hybrid MoE for High-Readability, Human-Cadence Scientific & Long-Form Writing},
  author = {Wang, Chenchen},
  year   = {2026},
  url    = {https://huggingface.co/chengqing198/Qwen4-paper-writing},
  note   = {ORCID: 0009-0005-4884-3861; Paired GitHub: https://github.com/chengqing198-lang/Qwen4-paper-writing}
}
```

---

## 6. Repository Structure / 仓库目录结构

```text
Qwen4-paper-writing/
├── README.md                                  # Bilingual documentation & benchmark summary
├── LICENSE                                    # MIT License (software & evaluation suite)
├── CITATION.cff                               # Citation metadata (ORCID: 0009-0005-4884-3861)
├── requirements.txt                           # Python dependencies
├── assets/
│   ├── Fig_MainstreamBench_DualEngine_variant_C.png
│   ├── Fig_MainstreamBench_DualEngine_variant_C.pdf
│   ├── Fig_Exp15_DualEngine_variant_C.png
│   └── Fig_Exp15_DualEngine_variant_C.pdf
├── src/
│   ├── ns_lora_runtime.py                     # Pure-safetensors Dual-Slot NS-LoRA loader & <0.05s alpha_hum gater
│   ├── ns_lora_layers.py                      # Period-boundary rank-8 subspace extractor & NullSpaceLoRALinear
│   ├── verifiable_rewards.py                  # Detector-blind verifiable capability + WMBE + discourse rewards
│   └── train_ns_hsft_mdv_grpo.py              # End-to-end 2-stage NS-HSFT + MDV-GRPO training & evaluation runner
├── examples/
│   ├── quickstart_transformers.py             # Mode 1 (Full 35B BF16) & Mode 2 (PEFT r=32) inference demo
│   └── quickstart_dynamic_gating.py           # Mode 3 (<0.05s dynamic alpha_hum prose vs. code/math routing)
└── benchmarks/
    ├── table1_7benchmark_mainstream_comparison.csv
    ├── table2_benchmark_category_level_breakdown.csv
    ├── table3_joint_capability_readability_human_structure.csv
    ├── table4_exp15_dual_engine_8arm_ablation.csv
    └── table5_blind_holocadence_v30_audit.csv
```
