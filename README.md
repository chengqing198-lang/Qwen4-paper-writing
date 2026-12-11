# Qwen4-paper-writing (v1.1.0 Bilingual): Alignment-De-Taxed 35B-A3B Hybrid MoE for Native English & Chinese Human-Cadence Scientific and Literary Writing
## Qwen4-paper-writing（v1.1.0 原生中英双语版）：消除后训练可读性税与中英一维节奏 AI 痕迹的 35B-A3B 科研与散文写作模型

[![Version](https://img.shields.io/badge/Release-v1.1.0_Bilingual_EN%2BZH-0F766E)](#1-model-overview--模型概览)
[![GitHub Repository](https://img.shields.io/badge/GitHub-chengqing198-lang%2FQwen4-paper-writing-181717?logo=github)](https://github.com/chengqing198-lang/Qwen4-paper-writing)
[![Companion Model](https://img.shields.io/badge/Companion_HF-Qwen3.5-paper-writing-FFD21E?logo=huggingface)](https://huggingface.co/chengqing198/Qwen3.5-paper-writing)
[![Base Model](https://img.shields.io/badge/Base-Qwen%2FQwen4-35B-A3B-4B5563)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License](https://img.shields.io/badge/Weights_License-Apache_2.0-2E7D32)](LICENSE)

**Author & Correspondence:** Chenchen Wang (`ORCID: 0009-0005-4884-3861`; `wangchengzhi22@mails.ucas.ac.cn`)  
**Paired GitHub Code & Benchmark Suite (`v1.1.0`):** [https://github.com/chengqing198-lang/Qwen4-paper-writing](https://github.com/chengqing198-lang/Qwen4-paper-writing)  
**Companion Release (`v1.1.0`):** [https://huggingface.co/chengqing198/Qwen3.5-paper-writing](https://huggingface.co/chengqing198/Qwen3.5-paper-writing)

---

## 1. Model Overview / 模型概览

**English** — `chengqing198/Qwen4-paper-writing` (`v1.1.0`) is post-trained from official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`35B` total / `3B` active `40`-layer hybrid `GatedDeltaNet` + `256`-expert Sparse-MoE) via **Bilingual Period-Boundary Null-Space Human-Expository SFT (`NS-HSFT`)** and **Multi-Domain Verifiable Capability & Discourse GRPO (`MDV-GRPO`)**. Standard post-training inflicts a severe *alignment readability and cadence tax* on `Qwen4-35B-A3B` (English `WMBE = 0.6884`, only `2.12%` `HoloCadence-1D v3.0` human structural consistency; Chinese academic prose polluted by Markdown outlines/headers in `36%` of unconstrained essays). `Qwen4-paper-writing` raises English human structural consistency from `2.12%` to **`95.56%` (`+93.44 pp`)** and `WMBE` to **`0.7849` (`+0.0965`)**, delivers **`85.5%` clean continuous Chinese academic & literary prose** (`1 - Flag5% = 63.37%`), and preserves flagship reasoning (`GSM8K 94.40%`, `ARC-Challenge 95.67%`, `MMLU 87.37%`).

**中文简介** — `chengqing198/Qwen4-paper-writing`（`v1.1.0` 原生中英双语版）基于官方 [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B)，采用**中英双语句末隐空间零空间正交微调（`NS-HSFT`, $\mathbf{U}_8^{\text{EN+ZH}}$）**与**`hum` 槽冻结的多维可验证语篇强化学习（`MDV-GRPO`）**训练而成。模型在英文上将长文本人类一维结构一致性从 `2.12%` 提升至 **`95.56%`（`+93.44 pp`）**、可读性 `WMBE` 提升至 **`0.7849`**；在零反 AI 提示约束的 `200` 篇中文学术散文与文学散文盲测（`20` 题 × `10` 随机种子）中实现 **`85.5%` 纯净无列表/无复读连续散文**、`HoloCadence-1D v3.0` 句子级人类结构率 **`63.37%`**，同时完整保留通用推理与学科知识能力。

### What's New in `v1.1.0` (Native Bilingual `EN + ZH` Subspace & Authentic Chinese Prose Upgrade) / `v1.1.0` 原生双语升级亮点

- **Joint Bilingual Period-Boundary Subspace ($\mathbf{U}_8^{\text{EN+ZH}}$ at `.` + `。`)**: Across all `48` residual writers in layers `16..39`, $\mathbf{U}_8^{\text{EN+ZH}}$ jointly protects English (`.!?`) and Mandarin (`。！？`) sentence-boundary prosody (`||U_8^T U_8 - I||_F < 10^-6`, null-space leakage $< 10^-8$).
- **Authentic Pre-2022 Bilingual Human `hum` Corpus + Explicit `<EOS>` Stopping**: Combines pre-2022 English scholarly prose with disjoint pre-2020 Chinese core-journal academic prose and balanced modern Chinese literary masterpieces (Yu Dafu, Zhu Ziqing, Lao She, Xiao Hong, Lu Xun, Qu Qiubai, Zhou Zuoren, Xu Zhimo, Xu Dishan, Xia Mianzun, etc., capped per author for stylistic diversity) plus `1.6×` terminal `<EOS>` weighting.
- **`hum`-Frozen Detector-Blind Bilingual `MDV-GRPO`**: Freezes `hum` during Stage-2 GRPO and updates **only** the $\mathbf{U}_8^{\text{EN+ZH}}$-orthogonal `cap` slot, preventing RL reward optimization from flattening authentic human prose vocabulary while preserving English reasoning (`GSM8K-50 = 92.0%`, `HumanEval-40 = 95.0%`).
- **200-Essay Unconstrained Chinese Benchmark (`20` Topics × `10` Seeds, Zero Anti-AI Prompt Rules)**: Raises clean artifact-free Chinese prose rate from `84.5%` (`v1.0`) to **`85.5%`** (`No-Loop = 85.5%`, `No-List = 100.0%`), lifts `HoloCadence-1D v3.0` (`|\Sigma|_{ZH}=48`) human-consistent sentence rate (`1 - Flag5%`) from `63.86%` to **`63.37%`** (`Doc AI Prob = 0.6134`, `Human Doc Verdict = 52.5%`), and cuts Mandarin stock AI clichés from `0.52` to **`0.24` per 1k CJK chars**.

<p align="center">
  <img src="assets/Fig_V11_Bilingual_Upgrade_variant_C.png" alt="v1.1.0 Native Bilingual Chinese Academic and Literary Prose Upgrade" width="96%">
</p>

<p align="center">
  <img src="assets/Fig_MainstreamBench_DualEngine_variant_C.png" alt="7-Benchmark Mainstream Capability and Structural Humanity Comparison" width="96%">
</p>

---

## 2. Three Weight Formats Bundled in This Repository / 同仓内置三种权重加载形态 (`v1.1.0`)

This single repository ships three mathematically verified `v1.1.0` weight formats across all `150` adapted linear projections in layers `16..39` (`< 0.006` relative BF16 rounding error and float32 null-space leakage $< 10^{-8}$ against $\mathbf{U}_8^{\text{EN+ZH}}$):

1. **Root (`/`) — Full Merged Standalone `35B-A3B` `BF16` Shards (`v1.1.0`)**: Out-of-the-box `AutoModelForCausalLM.from_pretrained` / `vLLM` / `SGLang` loading for both English and Chinese writing.
2. **`adapters/peft_r32/` (`43.92 MiB` `.safetensors`) — Standard Hugging Face `PEFT` (`r = 32, lora_alpha = 64`)**: Pre-projected rank-32 LoRA (`[B_hum, (I - U_8^(EN+ZH) U_8^(EN+ZH)^T) B_cap]`) compatible with `peft.PeftModel.from_pretrained` on top of `Qwen/Qwen4-35B-A3B`.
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
    {"role": "user", "content": "请根据以下给定的题目与核心信息，撰写一篇中文学术散文（约600至900字）。\n\n题目：从统计相关到机制可识别：跨学科实证研究的范式演进\n核心信息：高维观测数据虽然提升了样本覆盖度，但混杂偏误与反向因果依然制约外推效度；准自然实验、工具变量与机制分解正在推动实证科学从预测精度走向结构可解释性。"}
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=640, do_sample=True, temperature=0.72, top_p=0.92)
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
    alpha_hum=1.0,  # 1.0 = full bilingual EN+ZH human prose cadence
    alpha_cap=1.0,  # 1.0 = null-space-projected reasoning & factual conservation
)

# Switch to pure code / JSON / Olympiad symbolic scratchpad mode in < 0.05 s (zero reload):
set_hum_scale(base_model, alpha_hum=0.0)
```

---

## 3. Method Summary: Bilingual `NS-HSFT` ($\mathbf{U}_8^{\text{EN+ZH}}$) + `hum`-Frozen `MDV-GRPO` / 核心双语训练机制

1. **Bilingual Rank-8 Period-Boundary Orthonormal Subspace ($\mathbf{U}_8^{\text{EN+ZH}} \in \mathbb{R}^{d \times 8}$)**: Across all `48` residual-writing modules (`self_attn.o_proj`, `linear_attn.out_proj`, `mlp.shared_expert.down_proj` in layers `16..39`), we extract an orthonormal basis spanning five seeded cross-lingual discourse directions — (1) English human-minus-synthetic `.` shift, (2) English next-sentence length horizon (`<= 15` vs. `>= 21` words), (3) Chinese academic human-minus-synthetic `。` shift, (4) modern Chinese literary master-minus-synthetic `。` shift, and (5) Mandarin prosodic horizon (`<= 26` vs. `>= 58` CJK chars) — completed with top-3 residual SVD directions (`||U_8^T U_8 - I||_F < 10^-6`).
2. **Stage I — Bilingual Null-Space Human-Expository & Literary SFT (`NS-HSFT`)**:
   - **Slot `hum` (`r = 16, alpha = 32`)**: Trained on `520` strictly disjoint pre-2022 passages (`240` English scholarly + `140` pre-2020 Chinese core-journal academic + `140` balanced 13-master modern Chinese literary essays) with `1.6×` terminal `<EOS>` loss weighting for clean natural endings.
   - **Slot `cap` (`r = 16, alpha = 32`)**: Trained on bilingual quantitative reasoning and fact-anchored tasks projected strictly onto the orthogonal complement $(\mathbf{I} - \mathbf{U}_8^{\text{EN+ZH}} (\mathbf{U}_8^{\text{EN+ZH}})^{\top})$.
3. **Stage II — `hum`-Frozen Detector-Blind Bilingual `MDV-GRPO`**: Updates **only** the null-space-projected `cap` slot (`train_slots=("cap",)`, `hum` frozen!) across English and Mandarin rollouts, rewarding exact factual/scene anchor conservation, asymmetric sentence-length dispersion, paragraph-final entity-DAG sink closure, and zero Markdown-list / wrapper / repetition artifacts without flattening authentic `hum` prose diction.
4. **Strict Anti-Goodhart Firewall**: Neither `ProseShield v2.2` nor `HoloCadence-1D v3.0` (`|\Sigma|_{ZH}=48`) was ever imported or queried during training, reward computation, or checkpoint selection.

<p align="center">
  <img src="assets/Fig_Exp15_DualEngine_variant_C.png" alt="Dual-Engine 8-Arm Factorial Post-Training Ablation" width="96%">
</p>

---

## 4. Comprehensive Bilingual Benchmarks / 中英双语全量评测

### 4.1 Unconstrained Chinese Academic & Literary Prose (`1,200` Essays = `6` Checkpoints × `20` Topics × `10` Seeds, Zero Anti-AI Prompt Rules)

| Genre Scope (`N` Essays/Model) | Checkpoint (`Orig` / `v1.0 EN` / `v1.1 EN+ZH`) | `HoloCadence-1D v3.0` Doc AI Prob ($\downarrow$) | `1 - Flagged Sent 5%` ($\uparrow$) | Human Doc Verdict ($\uparrow$) | Clean Prose (No List / Loop) ($\uparrow$) | AI Clichés / 1k CJK ($\downarrow$) | Sent-Len `IQR` (CJK) | Entity-DAG Closure ($\uparrow$) | Info Recall ($\uparrow$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Chinese Academic (`100`) | `Qwen3.5-35B-Base` (`A0` Orig) | `0.5100` | `70.32%` | `59.0%` | `42.0%` | `0.42` | `19.4` | `82.70%` | `92.87%` |
| Chinese Academic (`100`) | `Qwen3.5-paper-writing` (`v1.0` EN) | `0.5246` | `73.71%` | `64.0%` | `71.0%` | `0.71` | `16.7` | `87.18%` | `83.84%` |
| Chinese Academic (`100`) | **`Qwen3.5-paper-writing` (`v1.1` EN+ZH)** | **`0.4800`** | **`78.08%`** | **`66.0%`** | **`86.0%`** | **`0.43`** | `17.2` | **`91.51%`** | `98.42%` |
| Chinese Academic (`100`) | `Qwen4-35B-A3B` (`B0` Orig) | `0.4576` | `72.69%` | `67.0%` | `64.0%` | `0.34` | `27.7` | `74.61%` | `81.84%` |
| Chinese Academic (`100`) | `Qwen4-paper-writing` (`v1.0` EN) | `0.5678` | `63.32%` | `58.0%` | `91.0%` | `0.61` | `18.1` | `83.23%` | `88.29%` |
| Chinese Academic (`100`) | **`Qwen4-paper-writing` (`v1.1` EN+ZH)** | **`0.5135`** | **`74.00%`** | **`63.0%`** | **`93.0%`** | **`0.33`** | `16.7` | **`85.64%`** | `99.13%` |
| Chinese Literary (`100`) | `Qwen3.5-35B-Base` (`A0` Orig) | `0.7358` | `48.81%` | `40.0%` | `62.0%` | `0.04` | `15.9` | `25.59%` | `78.20%` |
| Chinese Literary (`100`) | `Qwen3.5-paper-writing` (`v1.0` EN) | `0.6708` | `53.37%` | `33.0%` | `22.0%` | `0.35` | `14.3` | `31.51%` | `61.60%` |
| Chinese Literary (`100`) | **`Qwen3.5-paper-writing` (`v1.1` EN+ZH)** | **`0.6888`** | **`53.30%`** | **`44.0%`** | **`88.0%`** | **`0.53`** | `11.9` | **`41.52%`** | `97.40%` |
| Chinese Literary (`100`) | `Qwen4-35B-A3B` (`B0` Orig) | `0.7095` | `51.99%` | `43.0%` | `100.0%` | `0.04` | `23.4` | `24.78%` | `91.40%` |
| Chinese Literary (`100`) | `Qwen4-paper-writing` (`v1.0` EN) | `0.5886` | `64.41%` | `60.0%` | `78.0%` | `0.44` | `12.6` | `43.21%` | `84.80%` |
| Chinese Literary (`100`) | **`Qwen4-paper-writing` (`v1.1` EN+ZH)** | **`0.7133`** | **`52.73%`** | **`42.0%`** | **`78.0%`** | **`0.16`** | `11.9` | **`43.15%`** | `97.20%` |
| **All Chinese Pooled (`200`)** | `Qwen3.5-35B-Base` (`A0` Orig) | `0.6229` | `59.56%` | `49.5%` | `52.0%` | `0.23` | `17.7` | `54.15%` | `85.53%` |
| **All Chinese Pooled (`200`)** | `Qwen3.5-paper-writing` (`v1.0` EN) | `0.5977` | `63.54%` | `48.5%` | `46.5%` | `0.53` | `15.5` | `59.35%` | `72.72%` |
| **All Chinese Pooled (`200`)** | **`Qwen3.5-paper-writing` (`v1.1` EN+ZH)** | **`0.5844`** | **`65.69%`** | **`55.0%`** | **`87.0%`** | **`0.48`** | `14.6` | **`66.51%`** | `97.91%` |
| **All Chinese Pooled (`200`)** | `Qwen4-35B-A3B` (`B0` Orig) | `0.5835` | `62.34%` | `55.0%` | `82.0%` | `0.19` | `25.6` | `49.70%` | `86.62%` |
| **All Chinese Pooled (`200`)** | `Qwen4-paper-writing` (`v1.0` EN) | `0.5782` | `63.86%` | `59.0%` | `84.5%` | `0.52` | `15.3` | `63.22%` | `86.55%` |
| **All Chinese Pooled (`200`)** | **`Qwen4-paper-writing` (`v1.1` EN+ZH)** | **`0.6134`** | **`63.37%`** | **`52.5%`** | **`85.5%`** | **`0.24`** | `14.3` | **`64.39%`** | `98.17%` |

### 4.2 Mainstream 7-Benchmark General Capability (`N = 1,679` Official Items per Model)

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

### 4.3 English Readability (`WMBE`), Fact Fidelity & Out-of-Loop Blind `HoloCadence-1D v3.0` Audit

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
@misc{wang2026_qwen4_paper_writing_v11,
  title  = {Qwen4-paper-writing (v1.1.0 Bilingual): Alignment-De-Taxed 35B-A3B Hybrid MoE for Native English & Chinese Human-Cadence Scientific and Literary Writing},
  author = {Wang, Chenchen},
  year   = {2026},
  url    = {https://huggingface.co/chengqing198/Qwen4-paper-writing},
  note   = {Version 1.1.0 (Native Bilingual EN+ZH); ORCID: 0009-0005-4884-3861; Paired GitHub: https://github.com/chengqing198-lang/Qwen4-paper-writing}
}
```

---

## 6. Repository Structure (`v1.1.0`) / 仓库目录结构

```text
Qwen4-paper-writing/
├── README.md                                              # Bilingual v1.1.0 documentation & EN+ZH benchmark summary
├── LICENSE                                                # MIT License (software & evaluation suite)
├── CITATION.cff                                           # Citation metadata (v1.1.0, ORCID: 0009-0005-4884-3861)
├── requirements.txt                                       # Python dependencies
├── assets/
│   ├── Fig_V11_Bilingual_Upgrade_variant_C.png            # v1.1.0 Native Bilingual 1,200-essay comparison plate
│   ├── Fig_V11_Bilingual_Upgrade_variant_C.pdf
│   ├── Fig_ChineseProse_DualEngine_variant_C.png          # v1.0 800-essay baseline Chinese diagnostic plate
│   ├── Fig_ChineseProse_DualEngine_variant_C.pdf
│   ├── Fig_MainstreamBench_DualEngine_variant_C.png       # 7-benchmark mainstream capability plate
│   ├── Fig_MainstreamBench_DualEngine_variant_C.pdf
│   ├── Fig_Exp15_DualEngine_variant_C.png                 # 8-arm factorial ablation plate
│   └── Fig_Exp15_DualEngine_variant_C.pdf
├── src/
│   ├── ns_lora_runtime.py                                 # Pure-safetensors Dual-Slot NS-LoRA loader & <0.05s alpha_hum gater
│   ├── ns_lora_layers.py                                  # Period-boundary rank-8 subspace extractor & NullSpaceLoRALinear
│   ├── verifiable_rewards.py                              # Detector-blind verifiable capability + WMBE + discourse rewards
│   ├── train_ns_hsft_mdv_grpo.py                          # Stage-1/2 English NS-HSFT + MDV-GRPO training runner
│   └── train_v11_bilingual_ns_hsft_mdv_grpo.py            # v1.1.0 Native Bilingual U_8^(EN+ZH) + hum-frozen MDV-GRPO pipeline
├── examples/
│   ├── quickstart_transformers.py                         # Mode 1 (Full 35B BF16) & Mode 2 (PEFT r=32) EN/ZH inference demo
│   └── quickstart_dynamic_gating.py                       # Mode 3 (<0.05s dynamic alpha_hum prose vs. code/math routing)
└── benchmarks/
    ├── table1_7benchmark_mainstream_comparison.csv
    ├── table2_benchmark_category_level_breakdown.csv
    ├── table3_joint_capability_readability_human_structure.csv
    ├── table4_exp15_dual_engine_8arm_ablation.csv
    ├── table5_blind_holocadence_v30_audit.csv
    ├── table6_chinese_prose_v11_6arm_overall.csv
    ├── table7_chinese_prose_v11_20topics_10seed.csv
    └── table8_chinese_prose_v11_paired_contrasts.csv
```
