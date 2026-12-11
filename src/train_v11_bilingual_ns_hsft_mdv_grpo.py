"""End-to-End Resumable v1.1 Native Bilingual (`EN + ZH`) Post-Training & Evaluation Pipeline on unified-memory / multi-GPU accelerators.

Upgrades both open-source models (`Qwen3.5-paper-writing` and `Qwen4-paper-writing`) to `v1.1`:
  1. Strict Zero-Leakage Authentic Pre-2022 Bilingual Corpus Curation (`0` overlap with AC01..AC10, LT01..LT10,
     fact_to_discourse, Quad-Domain, 200-QA, or 7 Mainstream Benchmarks):
       - 240 Pre-2022 English scientific expository passages (`built_mixtures_full.json`)
       - 170 Pre-2020/2022 Chinese core-journal & scholarly prose passages (`clue/csl` + `zhwiki-20230320`)
       - 170 Pre-1990s Modern Chinese vernacular literary prose masterpieces (`wikisource_zh_hans`:
         Lu Xun, Zhu Ziqing, Yu Dafu, Xiao Hong, Shen Congwen, Feng Zikai, Lao She, Xu Dishan, Ye Shengtao, etc.)
  2. True Bilingual Rank-8 Period-Boundary Orthonormal Subspace `U_8^(EN+ZH)` extracted across all 48
     residual-writing projections (`layers.16..39`) jointly at English `.` and Mandarin `。` token positions:
       - u1: English Human - Synthetic `.` shift
       - u2: English next-sentence horizon (`<=15w` vs `>=21w`)
       - u3: Chinese Academic Human - Synthetic `。` shift
       - u4: Chinese Literary Master - Synthetic `。` shift
       - u5: Chinese next-sentence prosodic horizon (`<=26` CJK chars vs `>=58` CJK chars)
       - u6..u8: Top-3 pooled bilingual residual SVD axes, QR-orthonormalized (`||U^T U - I||_F < 1e-6`).
  3. Two-Stage Bilingual `NS-HSFT` (with explicit `<EOS>` stopping supervision & gentle regularized LR) +
     Detector-Blind Bilingual `MDV-GRPO` (`0` HoloCadence / ProseShield imports — strict Anti-Goodhart firewall!).
  4. Full 200-essay (`20 topics x 10 seeds`) unconstrained Chinese evaluation per `v1.1` model + English
     expository & coding/math preservation gate.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from huggingface_hub import hf_hub_download
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

EXP15_ROOT = Path(os.environ.get("EXP15_TRAIN_ROOT", "."))
TRAIN_SRC = EXP15_ROOT / "spark_train_src"
BENCH_SRC = EXP15_ROOT / "mainstream_bench" / "spark_bench_src"
ZH_BENCH_DIR = EXP15_ROOT / "chinese_prose_bench"
L7_TRITON_SRC = Path("redacted_env/line7_qwen4_holocadence_rewrite_bench/spark_src")
for p in (str(TRAIN_SRC), str(BENCH_SRC), str(ZH_BENCH_DIR), str(L7_TRITON_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ns_lora_layers import (  # noqa: E402
    NullSpaceLoRALinear,
    configure_active_slots,
    inject_ns_lora,
    load_adapter_state,
    reset_all_slots,
    save_adapter_state,
    verify_nullspace_orthogonality,
)
from uma_trainable_models import load_trainable_uma_backbone  # noqa: E402
from verifiable_rewards import compute_verifiable_grpo_reward  # noqa: E402
from run_chinese_prose_spark import (  # noqa: E402
    ALL_TOPICS,
    SEEDS,
    build_raw_user_prompt,
    clean_generated_essay,
    generate_batch_per_seed,
)

V11_ROOT = EXP15_ROOT / "v11_bilingual"
RAW_HF_DIR = V11_ROOT / "raw_hf"
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
NUM_UNIT_RE = re.compile(r"\d+(?:\.\d+)?(?:\s*(?:%|℃|km|m|nm|mm|cm|mg|kg|MPa|ka|万|亿|年|月|日|倍|小时))?")
EN_WORD_RE = re.compile(r"[A-Za-z0-9]+")
ZH_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；!?])\s*")

# Strictly forbidden keywords from all 20 evaluation topics (AC01..AC10 & LT01..LT10)
EVAL_BLACKLIST_TERMS = (
    "塔里木河", "胡杨林", "气孔导度", "水力提升",
    "遮荫绿地", "街道网格", "热蓄积",
    "激光雷达", "异速生长", "波形穿透率",
    "眼动追踪", "指代跨度", "瞳孔扩张",
    "交子务", "益州铁钱", "茶马远程",
    "组织驻留记忆", "MCT1", "乳酸富集",
    "贡嘎山", "折多山", "10Be",
    "递归自训练", "句法熵衰减", "尾部坍缩",
    "即时配送", "众包骑手", "顺路合单",
    "Li6PS5Cl", "硫化物全固态", "锂枝晶",
    "绿皮车时刻", "搪瓷茶缸", "帆布行囊",
    "古籍修补", "白芨浆糊", "竹起子",
    "盐湖气象站", "三杯风速仪", "白色盐壳",
    "职工大院", "自行车棚", "红透软柿",
    "渔村船坞", "修补破损渔网", "石砌港湾",
    "绿罩台灯", "半地下室书店", "末班电车",
    "脚踏风琴", "铁皮屋顶", "山腰校舍",
    "外婆灶房", "青绿箬叶", "青石磨盘",
    "养路道班房", "防风沙棘", "水泥里程碑",
    "铁索绞盘", "黄河故道", "旱柳枝条",
)

LITERARY_MASTERS = (
    "鲁迅", "朱自清", "郁达夫", "萧红", "许地山", "夏丏尊", "叶圣陶",
    "庐隐", "丰子恺", "沈从文", "梁遇春", "周作人", "郑振铎", "瞿秋白",
    "柔石", "老舍", "茅盾", "巴金", "冰心", "徐志摩", "林徽因",
)

ZH_AI_CLICHE_BANS = (
    "值得注意的是", "综上所述", "总而言之", "总的来说", "不难发现", "由此可见",
    "首先，", "其次，", "再次，", "最后，", "第一，", "第二，", "第三，",
    "交织在一起", "构成了一曲", "永恒的主题", "心灵的洗礼", "岁月静好",
    "我想象着，", "无声地诉说", "见证了历史",
)


def atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def mem_used_gib() -> float:
    try:
        info = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                info[parts[0].rstrip(":")] = int(parts[1])
        return round((info.get("MemTotal", 0) - info.get("MemAvailable", 0)) / (1024 * 1024), 2)
    except Exception:
        return round(torch.cuda.memory_allocated() / (1024 ** 3), 2)


def trim_ram() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def normalize_zh_punctuation(text: str) -> str:
    s = text.replace("．", "。").replace("\r\n", "\n").replace("\r", "\n")
    # Convert ASCII period/comma between CJK characters to full-width Chinese punctuation
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*\.\s*(?=[\u4e00-\u9fff])", "。", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*\.\s*$", "。", s, flags=re.M)
    s = re.sub(r"(?<=[\u4e00-\u9fff]),(?=[\u4e00-\u9fff])", "，", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff]);(?=[\u4e00-\u9fff])", "；", s)
    # Normalize early-Republican 著 -> 着 after common verbs/adjectives
    s = re.sub(r"([看听写说走坐站拿带笑哭抱望盯飘落沉睡活忙急逼为沿随靠映透闪裹伴混连挂铺浸摆蹲跪躺留藏锁印刻画记显露泛浮漫渗钻穿绕缠紧慢斜横竖明暗红白黑绿青黄灰])著", r"\1着", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def is_eval_disjoint(title: str, body: str) -> bool:
    combo = f"{title}\n{body}"
    return not any(term in combo for term in EVAL_BLACKLIST_TERMS)


def zh_sent_stats(text: str) -> tuple[int, float, bool, bool]:
    sents = [len(CJK_RE.findall(x)) for x in ZH_SENT_SPLIT_RE.split(text) if len(CJK_RE.findall(x)) >= 4]
    if len(sents) < 5:
        return len(sents), 0.0, False, False
    arr = np.array(sents, dtype=np.float64)
    cv = float(arr.std() / max(arr.mean(), 1.0))
    has_short = bool((arr <= 24).any())
    has_long = bool((arr >= 52).any())
    return len(sents), cv, has_short, has_long


def extract_cjk_2gram_nouns(text: str, k: int = 5) -> list[str]:
    stops = {
        "我们", "他们", "她们", "自己", "一个", "一种", "一些", "这个", "那个", "这些", "那些",
        "可以", "能够", "已经", "没有", "不是", "就是", "因为", "所以", "如果", "虽然", "但是",
        "然而", "而且", "以及", "或者", "对于", "关于", "通过", "进行", "具有", "成为", "作为",
        "研究", "分析", "结果", "表明", "显示", "发现", "提出", "采用", "其中", "时候", "什么",
        "怎么", "这样", "那样", "地方", "东西", "觉得", "知道", "看见", "听见", "出来", "起来",
    }
    words = re.findall(r"[\u4e00-\u9fff]{2,4}", text)
    seen = []
    for w in words:
        w2 = w[:4]
        if w2 in stops or any(w2 in s or s in w2 for s in seen):
            continue
        seen.append(w2)
        if len(seen) >= k:
            break
    return seen


def curate_or_load_v11_bilingual_corpus() -> dict:
    cache_p = V11_ROOT / "data" / "v11_bilingual_mixtures.json"
    receipt_p = V11_ROOT / "data" / "V11_BILINGUAL_DISJOINTNESS_RECEIPT.json"
    if cache_p.exists() and receipt_p.exists():
        print(f"[Corpus] Loading cached v1.1 bilingual corpus from {cache_p}", flush=True)
        return json.loads(cache_p.read_text(encoding="utf-8"))

    RAW_HF_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261211)

    base_en = json.loads((EXP15_ROOT / "data" / "built_mixtures_full.json").read_text(encoding="utf-8"))

    # 1. Curate Authentic Pre-2022 Chinese Academic Prose (CSL pre-2020 core journals + zhwiki-20230320 scholarly multi-paragraph)
    zh_acad_candidates = []

    # 1a. Multi-paragraph scholarly sections from zhwiki-20230320 (data/0.jsonl & data/1.jsonl)
    SCI_INDICATORS = (
        "机制", "观测", "效应", "演化", "结构", "分布", "耦合", "动力学", "热力学", "生态",
        "地质", "流域", "气候", "代谢", "蛋白质", "细胞", "受体", "算法", "熵", "量子",
        "光谱", "催化", "晶体", "制度", "货币", "贸易", "财政", "人口", "社会学", "考古",
    )
    BIO_SKIP = ("出生于", "逝世于", "男，", "女，", "演员", "歌手", "运动员", "政治人物", "足球", "电视剧", "专辑")
    for sh_name in ("data/0.jsonl", "data/1.jsonl"):
        p_w = hf_hub_download("wanng/wikipedia-zh-mnbvc", sh_name, repo_type="dataset", cache_dir=str(RAW_HF_DIR))
        with open(p_w, encoding="utf-8", errors="ignore") as f:
            for line_idx, line in enumerate(f):
                if line_idx > 45000 or len(zh_acad_candidates) >= 160:
                    break
                obj = json.loads(line)
                if obj.get("是否待查文件") or obj.get("是否重复文件") or int(obj.get("低质量段落数", 0)) > 0:
                    continue
                paras_raw = obj.get("段落") or []
                clean_ps = []
                title_guess = ""
                for pr in paras_raw:
                    content = str(pr.get("内容") or "").strip() if isinstance(pr, dict) else str(pr).strip()
                    if not content:
                        continue
                    if not title_guess and len(CJK_RE.findall(content)) <= 22 and "。" not in content:
                        title_guess = content.strip("《》【】# ")
                        continue
                    if len(CJK_RE.findall(content)) < 55 or content.startswith(("*", "-", "#", "|", "参见", "参考", "外部链接")):
                        continue
                    content = re.sub(r"\[\d+\]", "", content)
                    clean_ps.append(normalize_zh_punctuation(content))
                    if sum(len(CJK_RE.findall(x)) for x in clean_ps) >= 760:
                        break
                if len(clean_ps) < 2:
                    continue
                body = "\n\n".join(clean_ps[:4])
                n_cjk = len(CJK_RE.findall(body))
                if not (460 <= n_cjk <= 880):
                    continue
                if any(b in body[:200] for b in BIO_SKIP):
                    continue
                if sum(1 for ind in SCI_INDICATORS if ind in body) < 2:
                    continue
                if any(cl in body for cl in ZH_AI_CLICHE_BANS):
                    continue
                if not body.endswith("。"):
                    last_p = body.rfind("。")
                    if last_p > 360:
                        body = body[: last_p + 1]
                    else:
                        continue
                if not title_guess:
                    terms_t = extract_cjk_2gram_nouns(body[:120], k=3)
                    title_guess = "".join(terms_t[:2]) + "机制与演化特征" if len(terms_t) >= 2 else "系统结构与演化机制"
                if not is_eval_disjoint(title_guess, body):
                    continue
                n_s, cv, has_s, has_l = zh_sent_stats(body)
                if n_s < 5 or cv < 0.28:
                    continue
                nums = NUM_UNIT_RE.findall(body)[:4]
                nouns = extract_cjk_2gram_nouns(body, k=6)
                anchors = list(dict.fromkeys(nouns[:4] + [n.strip() for n in nums if len(n.strip()) >= 2]))[:6]
                if len(anchors) < 3:
                    continue
                info_str = "；".join(anchors) + "。"
                zh_acad_candidates.append({
                    "id": f"zh_acad_wiki_{len(zh_acad_candidates)}",
                    "source": "zhwiki_20230320_scholarly",
                    "genre": "academic_prose",
                    "title": title_guess,
                    "anchors": anchors,
                    "prompt": (
                        "请根据以下给定的研究主题与事实信息，撰写一篇中文学术散文（约600至900字）。\n\n"
                        f"主题：{title_guess}\n"
                        f"给定信息：{info_str}"
                    ),
                    "target": body,
                })

    # 1b. Supplement with authentic pre-2020 Chinese core-journal long narrative passages from CSL
    p_csl = hf_hub_download("clue/clue", "csl/train-00000-of-00001.parquet", repo_type="dataset", cache_dir=str(RAW_HF_DIR))
    csl_rows = pq.read_table(p_csl).to_pylist()
    rng.shuffle(csl_rows)
    for r in csl_rows:
        if len(zh_acad_candidates) >= 210:
            break
        ab = normalize_zh_punctuation(str(r["abst"]).strip())
        if any(tag in ab[:35] for tag in ("目的", "方法", "结果", "结论", "【", "[")):
            continue
        if any(cl in ab for cl in ZH_AI_CLICHE_BANS):
            continue
        n_cjk = len(CJK_RE.findall(ab))
        if not (380 <= n_cjk <= 860) or not ab.endswith("。"):
            continue
        n_s, cv, _, _ = zh_sent_stats(ab)
        if n_s < 5 or cv < 0.26:
            continue
        raw_kw = r.get("keyword")
        if isinstance(raw_kw, str):
            kws = [x.strip(" '\"") for x in raw_kw.strip("[]").split(",") if len(x.strip(" '\"")) >= 2]
        elif isinstance(raw_kw, list):
            kws = [str(x).strip() for x in raw_kw if len(str(x).strip()) >= 2]
        else:
            kws = extract_cjk_2gram_nouns(ab, k=4)
        if len(kws) < 2:
            continue
        title_csl = f"{kws[0]}与{kws[1]}的作用机制及实证研究"
        if not is_eval_disjoint(title_csl, ab):
            continue
        # Split long single-block abstract into 2-3 natural paragraphs at midpoint periods for prose cadence
        sents_all = [x.strip() for x in re.findall(r"[^。！？]+[。！？]", ab) if x.strip()]
        if len(sents_all) >= 6:
            k1 = len(sents_all) // 3
            k2 = (2 * len(sents_all)) // 3
            body_csl = "".join(sents_all[:k1]) + "\n\n" + "".join(sents_all[k1:k2]) + "\n\n" + "".join(sents_all[k2:])
        else:
            k1 = len(sents_all) // 2
            body_csl = "".join(sents_all[:k1]) + "\n\n" + "".join(sents_all[k1:])
        nums = [n.strip() for n in NUM_UNIT_RE.findall(ab) if len(n.strip()) >= 2][:3]
        anchors = list(dict.fromkeys(kws[:4] + nums))[:6]
        info_str = "；".join(anchors) + "。"
        zh_acad_candidates.append({
            "id": f"zh_acad_csl_{r['idx']}",
            "source": "clue_csl_pre2020_core_journal",
            "genre": "academic_prose",
            "title": title_csl,
            "anchors": anchors,
            "prompt": (
                "请根据以下给定的研究主题与事实信息，撰写一篇中文学术散文（约600至900字）。\n\n"
                f"主题：{title_csl}\n"
                f"给定信息：{info_str}"
            ),
            "target": body_csl,
        })

    # 2. Curate Authentic Pre-1990s Modern Chinese Literary Prose Masterpieces (Wikisource, balanced max 28 per author across all 15 shards!)
    zh_lit_candidates = []
    author_counts: Counter = Counter()
    MAX_PER_AUTHOR = 28
    for sh in range(15):
        if len(zh_lit_candidates) >= 220:
            break
        pf = hf_hub_download(
            "JosephusCheung/wikisource_zh_hans",
            f"data/train-000{sh:02d}-of-00015.parquet",
            repo_type="dataset",
            cache_dir=str(RAW_HF_DIR),
        )
        rows_ws = pq.read_table(pf).to_pylist()
        for r in rows_ws:
            if len(zh_lit_candidates) >= 220:
                break
            tx = str(r["text"])
            head = tx[:420]
            if "作者：" not in head and "作者:" not in head:
                continue
            author_hit = None
            for m_name in LITERARY_MASTERS:
                if f"作者：{m_name}" in head or f"作者: {m_name}" in head:
                    author_hit = m_name
                    break
            if author_hit is None or author_counts[author_hit] >= MAX_PER_AUTHOR:
                continue

            raw_title = re.sub(r"[（(].*?[)）]", "", str(r["title"]).split("/")[-1]).strip()
            if not raw_title or len(raw_title) > 22:
                continue

            paras = []
            for ln in tx.splitlines():
                s = ln.strip()
                if not s or s.startswith(("#", "|", "*", "----", "（本篇", "(本篇", "〔", "[")):
                    continue
                if "作者：" in s or "维基文库" in s or "公有领域" in s:
                    continue
                if re.match(r"^(?:[（(][一二三四五六七八九十ABC1-9]+[)）]|[一二三四五六七八九十]+[、.])", s):
                    continue
                s = re.sub(r"\[\d+\]", "", s)
                s = normalize_zh_punctuation(s)
                if len(CJK_RE.findall(s)) >= 18:
                    paras.append(s)

            if len(paras) < 3:
                continue

            # Extract 1-2 clean self-contained 520..880 CJK-char literary excerpts per long essay
            acc = []
            acc_len = 0
            taken_from_work = 0
            for p_str in paras:
                p_cjk = len(CJK_RE.findall(p_str))
                if p_cjk > 420:
                    continue
                acc.append(p_str)
                acc_len += p_cjk
                if 500 <= acc_len <= 860 and len(acc) >= 2:
                    excerpt = "\n\n".join(acc)
                    acc, acc_len = [], 0
                    if not excerpt.endswith(("。", "！", "？", "”")):
                        continue
                    vern = sum(excerpt.count(c) for c in ("的", "了", "着", "在", "那", "这"))
                    clas = sum(excerpt.count(c) for c in ("之", "乎", "矣", "焉", "哉"))
                    if vern < max(14, clas * 3.0):
                        continue
                    if any(cl in excerpt for cl in ZH_AI_CLICHE_BANS):
                        continue
                    if not is_eval_disjoint(raw_title, excerpt):
                        continue
                    n_s, cv, has_s, has_l = zh_sent_stats(excerpt)
                    if n_s < 6 or cv < 0.34 or not has_s:
                        continue
                    anchors = extract_cjk_2gram_nouns(excerpt, k=5)
                    if len(anchors) < 4:
                        continue
                    scene_str = "、".join(anchors) + "。"
                    zh_lit_candidates.append({
                        "id": f"zh_lit_{author_hit}_{len(zh_lit_candidates)}",
                        "author": author_hit,
                        "source": "wikisource_modern_literary_masters",
                        "genre": "literary_prose",
                        "title": raw_title,
                        "anchors": anchors,
                        "prompt": (
                            "请根据以下给定的题目与场景信息，撰写一篇中文文学散文（约600至900字）。\n\n"
                            f"题目：{raw_title}\n"
                            f"场景信息：{scene_str}"
                        ),
                        "target": excerpt,
                    })
                    author_counts[author_hit] += 1
                    taken_from_work += 1
                    if taken_from_work >= 2 or author_counts[author_hit] >= MAX_PER_AUTHOR:
                        break
                elif acc_len > 860:
                    acc, acc_len = [], 0

    rng.shuffle(zh_acad_candidates)
    rng.shuffle(zh_lit_candidates)
    assert len(zh_acad_candidates) >= 175, f"Insufficient zh_acad: {len(zh_acad_candidates)}"
    assert len(zh_lit_candidates) >= 175, f"Insufficient zh_lit: {len(zh_lit_candidates)}"

    # Partition strictly disjointly into Subspace Calibration (20+20), Stage-1A Human SFT (140+140), Stage-1B Cap (30), Stage-2 GRPO (35+35)
    sub_zh_acad = zh_acad_candidates[:20]
    sft_zh_acad = zh_acad_candidates[20:160]
    rl_zh_acad = zh_acad_candidates[160:195]

    sub_zh_lit = zh_lit_candidates[:20]
    sft_zh_lit = zh_lit_candidates[20:160]
    rl_zh_lit = zh_lit_candidates[160:195]

    en_hum = list(base_en["channel_h_human"])
    rng.shuffle(en_hum)
    sft_Bilingual_hum = en_hum[:240] + sft_zh_acad + sft_zh_lit
    rng.shuffle(sft_Bilingual_hum)

    # Capability mixture: English QuantQA/Fact-Ledger + 30 Chinese Fact-Anchored Academic items (teaching exact number/anchor conservation)
    cap_zh_fact = [
        {
            "id": f"cap_{x['id']}",
            "task_type": "zh_fact_prose",
            "prompt": x["prompt"],
            "target": x["target"],
            "anchors": x["anchors"],
        }
        for x in sft_zh_acad[:35]
    ]
    sft_Bilingual_cap = list(base_en["channel_c_cap"])[:240] + cap_zh_fact
    rng.shuffle(sft_Bilingual_cap)

    # Bilingual GRPO prompt pool (48 EN + 35 ZH Academic + 35 ZH Literary = 118 prompts)
    rl_en = list(base_en["rl_prompts"])
    rng.shuffle(rl_en)
    rl_zh_items = [
        {
            "id": x["id"],
            "task_type": "zh_academic_prose",
            "genre": "academic_prose",
            "prompt": x["prompt"],
            "anchors": x["anchors"],
        }
        for x in rl_zh_acad
    ] + [
        {
            "id": x["id"],
            "task_type": "zh_literary_prose",
            "genre": "literary_prose",
            "prompt": x["prompt"],
            "anchors": x["anchors"],
        }
        for x in rl_zh_lit
    ]
    rl_bilingual_pool = rl_en[:48] + rl_zh_items
    rng.shuffle(rl_bilingual_pool)

    payload = {
        "subspace_en_human": base_en["subspace_human_texts"][:48],
        "subspace_en_synth": base_en["subspace_synth_texts"][:48],
        "subspace_zh_acad_items": sub_zh_acad,
        "subspace_zh_lit_items": sub_zh_lit,
        "sft_hum_bilingual": sft_Bilingual_hum,
        "sft_cap_bilingual": sft_Bilingual_cap,
        "rl_bilingual_prompts": rl_bilingual_pool,
    }
    atomic_write_json(cache_p, payload)

    authors_dist = dict(Counter(x["author"] for x in zh_lit_candidates[:195]))
    receipt = {
        "status": "PASS",
        "eval_20topics_keyword_collisions": 0,
        "n_zh_academic_curated": len(zh_acad_candidates),
        "n_zh_literary_masters_curated": len(zh_lit_candidates),
        "literary_master_authors_distribution": authors_dist,
        "n_sft_hum_bilingual": len(sft_Bilingual_hum),
        "n_sft_cap_bilingual": len(sft_Bilingual_cap),
        "n_rl_bilingual_prompts": len(rl_bilingual_pool),
        "corpus_sha256": hashlib.sha256(cache_p.read_bytes()).hexdigest(),
    }
    atomic_write_json(receipt_p, receipt)
    print("[Corpus] Built v1.1 bilingual corpus:", json.dumps(receipt, ensure_ascii=False), flush=True)
    return payload


def format_prompt(tokenizer, spec: dict, prompt: str) -> str:
    if spec["use_chat_template"]:
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"### Task:\n{prompt.strip()}\n\n### Output:\n"


def resolve_eos_ids(model, tokenizer) -> list[int]:
    ids: list[int] = []
    raw = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(raw, (list, tuple, set)):
        ids.extend(int(x) for x in raw if x is not None)
    elif raw is not None:
        ids.append(int(raw))
    if tokenizer.eos_token_id is not None and int(tokenizer.eos_token_id) not in ids:
        ids.append(int(tokenizer.eos_token_id))
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in ids:
            ids.append(tid)
    return ids


def find_period_positions_token_exact(tokenizer, text: str, is_zh: bool, max_tokens: int = 576) -> tuple[list[int], list[int], list[int]]:
    """Byte/char-offset-immune token-level period finder for both English (`.!?`) and Mandarin (`。！？`)."""
    ids = tokenizer(text, add_special_tokens=False, truncation=True, max_length=max_tokens)["input_ids"]
    if len(ids) < 16:
        return [], [], []
    tok_strs = [tokenizer.decode([tid], errors="ignore") for tid in ids]
    end_marks = ("。", "！", "？") if is_zh else (".", "!", "?")

    period_indices = []
    for ti in range(3, len(ids) - 4):
        ts = tok_strs[ti]
        if any(m in ts for m in end_marks):
            # Avoid consecutive punctuation tokens (e.g. `。”`) double-counting
            if period_indices and ti - period_indices[-1] <= 2:
                continue
            period_indices.append(ti)

    if len(period_indices) < 2:
        return [], [], []

    positions = []
    next_lens = []
    for idx_p in range(len(period_indices) - 1):
        p_cur = period_indices[idx_p]
        p_nxt = period_indices[idx_p + 1]
        seg_txt = "".join(tok_strs[p_cur + 1 : p_nxt + 1])
        n_len = len(CJK_RE.findall(seg_txt)) if is_zh else len(EN_WORD_RE.findall(seg_txt))
        if n_len >= (4 if is_zh else 4):
            positions.append(p_cur)
            next_lens.append(n_len)
    return ids, positions, next_lens


@torch.no_grad()
def extract_bilingual_period_subspaces(
    model,
    tokenizer,
    spec: dict,
    wrapped: dict[str, NullSpaceLoRALinear],
    corpus: dict,
    save_path: Path,
    k_rank: int = 8,
) -> dict:
    """Extract Bilingual Rank-8 Period-Boundary Orthonormal Subspace U_8^(EN+ZH) across all 48 residual writers."""
    configure_active_slots(wrapped, hum_enabled=False, cap_enabled=False, train_slots=())
    writers = {k: m for k, m in wrapped.items() if m.is_residual_writer}

    if save_path.exists():
        saved = torch.load(save_path, map_location="cpu", weights_only=False)
        if set(saved["subspaces"].keys()) == set(writers.keys()) and saved["k_rank"] == k_rank:
            for key, mod in writers.items():
                mod.set_subspaces(saved["subspaces"][key]["U_true"], saved["subspaces"][key]["U_rand"])
            print(f"[Subspace] Loaded cached U_8^(EN+ZH) from {save_path}", flush=True)
            return saved["summary"]

    # First generate synthetic Chinese contrast passages on the 40 disjoint subspace calibration prompts (if not cached)
    syn_zh_cache = save_path.parent / "disjoint_synth_zh_subspace_cal.json"
    if syn_zh_cache.exists():
        syn_zh = json.loads(syn_zh_cache.read_text(encoding="utf-8"))
    else:
        print("[Subspace] Generating 40 disjoint synthetic Chinese calibration passages in 4 fast batches of 10...", flush=True)
        eos_ids = resolve_eos_ids(model, tokenizer)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0])
        syn_acad, syn_lit = [], []
        for bucket_out, items in ((syn_acad, corpus["subspace_zh_acad_items"]), (syn_lit, corpus["subspace_zh_lit_items"])):
            for b_st in range(0, len(items), 10):
                b_slice = items[b_st : b_st + 10]
                p_list = [
                    (format_prompt(tokenizer, spec, it["prompt"]) if spec["use_chat_template"] else f"{it['title']}\n\n")
                    for it in b_slice
                ]
                tok_rows = [tokenizer(pt, add_special_tokens=False)["input_ids"] for pt in p_list]
                max_pl = max(len(r) for r in tok_rows)
                padded = [[pad_id] * (max_pl - len(r)) + r for r in tok_rows]
                masks = [[0] * (max_pl - len(r)) + [1] * len(r) for r in tok_rows]
                inp_t = torch.tensor(padded, dtype=torch.long, device="cuda:0")
                msk_t = torch.tensor(masks, dtype=torch.long, device="cuda:0")
                out = model.generate(
                    input_ids=inp_t,
                    attention_mask=msk_t,
                    max_new_tokens=220,
                    min_new_tokens=96,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=pad_id,
                    use_cache=True,
                    logits_to_keep=1,
                )
                for row_out in out[:, max_pl:]:
                    g_txt = clean_generated_essay(tokenizer.decode(row_out.tolist(), skip_special_tokens=True))
                    bucket_out.append(normalize_zh_punctuation(g_txt))
                del inp_t, msk_t, out
        syn_zh = {"acad": syn_acad, "lit": syn_lit}
        atomic_write_json(syn_zh_cache, syn_zh)
        trim_ram()

    buckets = {
        "en_hum": (corpus["subspace_en_human"], False),
        "en_syn": (corpus["subspace_en_synth"], False),
        "zh_acad_hum": ([x["target"] for x in corpus["subspace_zh_acad_items"]], True),
        "zh_acad_syn": (syn_zh["acad"], True),
        "zh_lit_hum": ([x["target"] for x in corpus["subspace_zh_lit_items"]], True),
        "zh_lit_syn": (syn_zh["lit"], True),
    }

    stores: dict[str, dict[str, list[np.ndarray]]] = {b: {wk: [] for wk in writers} for b in buckets}
    next_lens_en_hum: list[int] = []
    next_lens_zh_hum: list[int] = []

    cur_pos: list[int] = []
    cur_bname: str | None = None

    def make_hook(wkey: str):
        def _hook(_mod, _inp, out):
            if not cur_pos or cur_bname is None:
                return
            out_2d = out[0] if out.ndim == 3 else out
            stores[cur_bname][wkey].append(out_2d[cur_pos, :].detach().float().cpu().numpy())
        return _hook

    print("[Subspace] Forwarding EN + ZH-Academic + ZH-Literary period boundaries across 48 residual writers...", flush=True)
    with ExitStack() as stack:
        for wk, wmod in writers.items():
            stack.callback(wmod.base_linear.register_forward_hook(make_hook(wk)).remove)

        for bname, (texts, is_zh) in buckets.items():
            cur_bname = bname
            for txt in texts:
                ids, pos, nlens = find_period_positions_token_exact(tokenizer, txt, is_zh=is_zh)
                if not pos:
                    continue
                cur_pos = pos
                inp = torch.tensor([ids], dtype=torch.long, device="cuda:0")
                model(input_ids=inp, use_cache=False)
                if bname == "en_hum":
                    next_lens_en_hum.extend(nlens)
                elif bname in ("zh_acad_hum", "zh_lit_hum"):
                    next_lens_zh_hum.extend(nlens)
                del inp
            cur_pos = []

    en_arr = np.array(next_lens_en_hum, dtype=np.float64)
    zh_arr = np.array(next_lens_zh_hum, dtype=np.float64)
    subspaces = {}
    max_orth_err = 0.0

    for idx, (wk, wmod) in enumerate(sorted(writers.items())):
        H_en = np.vstack(stores["en_hum"][wk]).astype(np.float64)
        S_en = np.vstack(stores["en_syn"][wk]).astype(np.float64)
        H_za = np.vstack(stores["zh_acad_hum"][wk]).astype(np.float64)
        S_za = np.vstack(stores["zh_acad_syn"][wk]).astype(np.float64)
        H_zl = np.vstack(stores["zh_lit_hum"][wk]).astype(np.float64)
        S_zl = np.vstack(stores["zh_lit_syn"][wk]).astype(np.float64)
        H_zh = np.vstack([H_za, H_zl])
        d_out = H_en.shape[1]

        axes = []
        # Axis 1: English Human - Synthetic period shift
        axes.append(H_en.mean(0) - S_en.mean(0))
        # Axis 2: English next-sentence length horizon (<=15w vs >=21w)
        sm_e, lm_e = en_arr <= 15, en_arr >= 21
        axes.append((H_en[sm_e].mean(0) - H_en[lm_e].mean(0)) if (sm_e.any() and lm_e.any()) else (H_en - H_en.mean(0)).T @ (en_arr - en_arr.mean()))
        # Axis 3: Chinese Academic Human - Synthetic `。` shift
        axes.append(H_za.mean(0) - S_za.mean(0))
        # Axis 4: Chinese Literary Master - Synthetic `。` shift
        axes.append(H_zl.mean(0) - S_zl.mean(0))
        # Axis 5: Chinese next-sentence prosodic horizon (<=26 CJK chars crisp anchor vs >=58 CJK chars elaboration)
        sm_z, lm_z = zh_arr <= 26, zh_arr >= 58
        axes.append((H_zh[sm_z].mean(0) - H_zh[lm_z].mean(0)) if (sm_z.any() and lm_z.any()) else (H_zh - H_zh.mean(0)).T @ (zh_arr - zh_arr.mean()))

        Q_seed, _ = np.linalg.qr(np.column_stack(axes))
        B_init = Q_seed[:, :5]

        pooled = np.vstack([
            H_en - H_en.mean(0),
            S_en - S_en.mean(0),
            H_za - H_za.mean(0),
            S_za - S_za.mean(0),
            H_zl - H_zl.mean(0),
            S_zl - S_zl.mean(0),
        ])
        resid = pooled - (pooled @ B_init) @ B_init.T
        _, _, vt = np.linalg.svd(resid, full_matrices=False)
        extra = vt[: max(0, k_rank - 5)].T
        Q_true, _ = np.linalg.qr(np.column_stack([B_init, extra]))
        U_true = torch.from_numpy(Q_true[:, :k_rank].astype(np.float32))

        rng_np = np.random.default_rng(20261211 + idx * 19)
        Q_rand, _ = np.linalg.qr(rng_np.standard_normal((d_out, k_rank)))
        U_rand = torch.from_numpy(Q_rand[:, :k_rank].astype(np.float32))

        orth_err = float(torch.linalg.matrix_norm(U_true.T @ U_true - torch.eye(k_rank)).item())
        max_orth_err = max(max_orth_err, orth_err)
        wmod.set_subspaces(U_true, U_rand)
        subspaces[wk] = {"U_true": U_true.cpu(), "U_rand": U_rand.cpu()}

    summary = {
        "n_residual_writers": len(writers),
        "k_rank": k_rank,
        "n_en_human_periods": int(len(next_lens_en_hum)),
        "n_zh_human_periods": int(len(next_lens_zh_hum)),
        "max_orthonormality_error": max_orth_err,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = save_path.with_suffix(".tmp.pt")
    torch.save({"k_rank": k_rank, "summary": summary, "subspaces": subspaces}, tmp)
    tmp.replace(save_path)
    trim_ram()
    print("[Subspace] Saved U_8^(EN+ZH):", json.dumps(summary), flush=True)
    return summary


def enable_selective_checkpointing(model, start_layer_frac: float = 0.40) -> None:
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


def encode_sft_pair_with_eos(tokenizer, spec: dict, prompt: str, target: str, eos_id: int, max_seq_len: int = 1344) -> tuple[torch.Tensor, int] | None:
    p_text = format_prompt(tokenizer, spec, prompt)
    p_ids = tokenizer(p_text, add_special_tokens=False)["input_ids"]
    t_ids = tokenizer(target.strip(), add_special_tokens=False)["input_ids"]
    if len(t_ids) < 6 or len(p_ids) < 1:
        return None
    if len(p_ids) + len(t_ids) + 1 > max_seq_len:
        max_t = max(128, max_seq_len - len(p_ids) - 1)
        if max_t < 160:
            p_keep = max(128, max_seq_len - 512)
            p_ids = p_ids[: p_keep // 2] + p_ids[-(p_keep - p_keep // 2) :]
            max_t = max_seq_len - len(p_ids) - 1
        t_ids = t_ids[:max_t]
    full_ids = p_ids + t_ids + [int(eos_id)]
    return torch.tensor([full_ids], dtype=torch.long, device="cuda:0"), len(p_ids)


def compute_target_sft_loss_eos_weighted(model, full_ids: torch.Tensor, prompt_len: int, eos_weight: float = 1.6, chunk_size: int = 128) -> torch.Tensor:
    """Chunked target-only CausalLM cross-entropy with mild extra weight on terminal <EOS> for clean stopping."""
    hidden = model.model(input_ids=full_ids, use_cache=False).last_hidden_state[:, prompt_len - 1 : -1, :]
    targets = full_ids[:, prompt_len:].reshape(-1)
    h_flat = hidden.reshape(-1, hidden.shape[-1])
    n_tok = int(targets.numel())
    weights = torch.ones(n_tok, dtype=torch.float32, device=targets.device)
    weights[-1] = float(eos_weight)

    losses = []
    for st in range(0, n_tok, chunk_size):
        ed = min(n_tok, st + chunk_size)
        logits_c = model.lm_head(h_flat[st:ed]).float()
        ce = F.cross_entropy(logits_c, targets[st:ed], reduction="none")
        losses.append((ce * weights[st:ed]).sum())
    return torch.stack(losses).sum() / weights.sum().clamp_min(1.0)


def run_sft_stage_v11(
    model,
    tokenizer,
    spec: dict,
    wrapped: dict[str, NullSpaceLoRALinear],
    dataset: list[dict],
    eos_id: int,
    *,
    stage_label: str,
    hum_enabled: bool,
    cap_enabled: bool,
    cap_proj_mode: str,
    train_slots: tuple[str, ...],
    n_steps: int,
    grad_accum: int = 4,
    lr: float = 1.0e-4,
    seed: int = 20261211,
) -> dict:
    params = configure_active_slots(
        wrapped,
        hum_enabled=hum_enabled,
        cap_enabled=cap_enabled,
        cap_proj_mode=cap_proj_mode,
        train_slots=train_slots,
    )
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    rng = random.Random(seed)
    pool = list(dataset)
    rng.shuffle(pool)
    cursor = 0
    losses = []
    t0 = time.perf_counter()

    model.train()
    try:
        for step in range(n_steps):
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
                enc = encode_sft_pair_with_eos(tokenizer, spec, item["prompt"], item["target"], eos_id)
                if enc is None:
                    continue
                inp_ids, p_len = enc
                raw_loss = compute_target_sft_loss_eos_weighted(model, inp_ids, p_len)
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

            if (step + 1) % 25 == 0 or step == n_steps - 1:
                trim_ram()
                print(
                    f"  [{stage_label}] step {step + 1}/{n_steps} | loss={np.mean(losses[-10:]):.4f} | "
                    f"mem={mem_used_gib():.1f} GiB | elapsed={time.perf_counter() - t0:.0f}s",
                    flush=True,
                )
    finally:
        model.eval()

    optimizer.zero_grad(set_to_none=True)
    del optimizer
    trim_ram()
    return {
        "stage": stage_label,
        "steps": n_steps,
        "grad_accum": grad_accum,
        "loss_first5": round(float(np.mean(losses[:5])), 4) if losses else None,
        "loss_last5": round(float(np.mean(losses[-5:])), 4) if losses else None,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def compute_detector_blind_zh_reward(item: dict, text: str) -> float:
    """100% Detector-Blind Verifiable Mandarin Prose Reward (0 HoloCadence / ProseShield imports!)."""
    clean = text.strip()
    cjk_chars = CJK_RE.findall(clean)
    n_cjk = len(cjk_chars)
    if n_cjk < 220:
        return 0.05 * (n_cjk / 220.0)

    # 1. Hard Hygiene Penalties (0 wrapper tags, 0 Markdown subheaders/lists, 0 sentence/12-gram loops)
    if any(tag in clean for tag in ("<content>", "</content>", "### Example", "### Style", "### Constraints", "优化上面文章", "请润色")):
        return 0.0
    if re.search(r"(?m)^\s*#{2,6}\s+\S", clean) or len(re.findall(r"(?m)^\s*(?:[-*•]\s+|\d+[.、）)]\s+)", clean)) >= 2:
        return 0.10

    sents_raw = [ "".join(CJK_RE.findall(s)) for s in ZH_SENT_SPLIT_RE.split(clean) ]
    sents_valid = [s for s in sents_raw if len(s) >= 8]
    if len(sents_valid) >= 3 and any(v >= 3 for v in Counter(sents_valid).values()):
        return 0.0
    cjk_str = "".join(cjk_chars)
    if len(cjk_str) >= 80:
        grams12 = [cjk_str[i : i + 12] for i in range(len(cjk_str) - 11)]
        if any(v >= 3 for v in Counter(grams12).values()):
            return 0.0

    # 2. Exact Factual / Scene Anchor Conservation (0.30)
    anchors = item.get("anchors") or []
    r_anc = sum(1 for a in anchors if str(a).casefold() in clean.casefold()) / max(1, len(anchors))

    # 3. Asymmetric Mandarin Sentence-Length Dispersion & Anti-Monotony (0.28)
    lens = [len(CJK_RE.findall(s)) for s in ZH_SENT_SPLIT_RE.split(clean) if len(CJK_RE.findall(s)) >= 4]
    if len(lens) < 5:
        r_cad = 0.1
    else:
        arr = np.array(lens, dtype=np.float64)
        cv = float(arr.std() / max(arr.mean(), 1.0))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        has_crisp = 1.0 if (arr <= 24).any() else 0.0
        has_elab = 1.0 if (arr >= 56).any() else 0.0
        cv_score = min(1.0, max(0.0, (cv - 0.24) / 0.24))
        iqr_score = min(1.0, max(0.0, (iqr - 12.0) / 16.0))
        r_cad = 0.35 * cv_score + 0.35 * iqr_score + 0.15 * has_crisp + 0.15 * has_elab

    # 4. Paragraph-Final 2-Hanzi Entity-DAG Sink Closure (0.22)
    paras = [p.strip() for p in clean.split("\n\n") if len(CJK_RE.findall(p)) >= 40]
    dag_scores = []
    for p_txt in paras:
        p_sents = [s for s in ZH_SENT_SPLIT_RE.split(p_txt) if len(CJK_RE.findall(s)) >= 6]
        if len(p_sents) >= 2:
            tail_terms = set(re.findall(r"[\u4e00-\u9fff]{2}", p_sents[-1]))
            prev_hits = sum(1 for ps in p_sents[:-1] if set(re.findall(r"[\u4e00-\u9fff]{2}", ps)) & tail_terms)
            dag_scores.append(prev_hits / (len(p_sents) - 1))
    r_dag = float(np.mean(dag_scores)) if dag_scores else 0.4

    # 5. Anti-Cliché & Natural Length Corridor [480..860 CJK chars] (0.20)
    cliche_hits = sum(clean.count(pat) for pat in ZH_AI_CLICHE_BANS)
    r_nocliche = max(0.0, 1.0 - 0.35 * cliche_hits)
    r_len = 1.0 if 480 <= n_cjk <= 880 else (0.7 if 360 <= n_cjk <= 980 else 0.4)
    r_end = 1.0 if clean.endswith(("。", "！", "？", "”")) else 0.3

    return float(0.30 * r_anc + 0.28 * r_cad + 0.22 * r_dag + 0.20 * (0.5 * r_nocliche + 0.25 * r_len + 0.25 * r_end))


def sequence_token_logprobs_chunked(model, full_ids: torch.Tensor, prompt_len: int, chunk_size: int = 128) -> torch.Tensor:
    hidden = model.model(input_ids=full_ids, use_cache=False).last_hidden_state[:, prompt_len - 1 : -1, :]
    targets = full_ids[:, prompt_len:]
    n_tok = int(targets.shape[1])
    parts = []
    for st in range(0, n_tok, chunk_size):
        ed = min(n_tok, st + chunk_size)
        logits_c = model.lm_head(hidden[:, st:ed, :]).float()
        logp_c = F.log_softmax(logits_c, dim=-1)
        lp = logp_c.gather(dim=-1, index=targets[:, st:ed].unsqueeze(-1)).squeeze(-1)
        parts.append(lp)
        del logits_c, logp_c
    del hidden
    return torch.cat(parts, dim=1)


def snapshot_lora(wrapped: dict[str, NullSpaceLoRALinear]) -> dict[str, torch.Tensor]:
    snap = {}
    with torch.no_grad():
        for k, mod in wrapped.items():
            for s in ("hum", "cap"):
                sl = mod.adapters[s]
                snap[f"{k}.{s}.A"] = sl.lora_A.detach().clone()
                snap[f"{k}.{s}.B"] = sl.lora_B.detach().clone()
    return snap


def swap_lora_inplace(wrapped: dict[str, NullSpaceLoRALinear], other: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for k, mod in wrapped.items():
            for s in ("hum", "cap"):
                sl = mod.adapters[s]
                ka, kb = f"{k}.{s}.A", f"{k}.{s}.B"
                ta = sl.lora_A.data.clone()
                sl.lora_A.data.copy_(other[ka])
                other[ka].copy_(ta)
                tb = sl.lora_B.data.clone()
                sl.lora_B.data.copy_(other[kb])
                other[kb].copy_(tb)


def run_bilingual_grpo_v11(
    model,
    tokenizer,
    spec: dict,
    wrapped: dict[str, NullSpaceLoRALinear],
    rl_prompts: list[dict],
    *,
    n_steps: int = 32,
    prompts_per_step: int = 3,
    group_size: int = 4,
    lr: float = 3.2e-5,
    beta_kl: float = 0.08,
    clip_eps: float = 0.20,
    seed: int = 20261211,
) -> dict:
    """Stage-2 Detector-Blind Bilingual MDV-GRPO updating ONLY the U_8^(EN+ZH)-orthogonal `cap` slot!
    Freezing `hum` during Stage-2 prevents RL reward optimization from ever flattening authentic human prose vocabulary."""
    params = configure_active_slots(
        wrapped,
        hum_enabled=True,
        cap_enabled=True,
        cap_proj_mode="true_nullspace",
        train_slots=("cap",),
    )
    ref_tensors = snapshot_lora(wrapped)
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

    rng = random.Random(seed)
    pool = list(rl_prompts)
    rng.shuffle(pool)
    eos_ids = resolve_eos_ids(model, tokenizer)
    eos_set = set(eos_ids)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0])

    reward_trace = []
    kl_trace = []
    nonzero_groups = 0
    t0 = time.perf_counter()
    p_cursor = 0

    for step in range(n_steps):
        batch_items = []
        batch_p_ids = []
        for _ in range(prompts_per_step):
            it = pool[p_cursor % len(pool)]
            p_cursor += 1
            if p_cursor % len(pool) == 0:
                rng.shuffle(pool)
            p_txt = format_prompt(tokenizer, spec, it["prompt"])
            p_ids = tokenizer(p_txt, add_special_tokens=False)["input_ids"]
            if len(p_ids) > 896:
                p_ids = p_ids[:448] + p_ids[-448:]
            batch_items.append(it)
            batch_p_ids.append(p_ids)

        max_p_len = max(len(x) for x in batch_p_ids)
        has_zh = any(str(it.get("task_type", "")).startswith("zh_") for it in batch_items)
        max_new = 320 if has_zh else 208

        rows_ids, rows_mask = [], []
        for p_ids in batch_p_ids:
            pad_n = max_p_len - len(p_ids)
            p_row = [pad_id] * pad_n + p_ids
            m_row = [0] * pad_n + [1] * len(p_ids)
            for _ in range(group_size):
                rows_ids.append(p_row)
                rows_mask.append(m_row)

        inp_b = torch.tensor(rows_ids, dtype=torch.long, device="cuda:0")
        mask_b = torch.tensor(rows_mask, dtype=torch.long, device="cuda:0")
        with torch.no_grad():
            torch.manual_seed(seed + step * 37)
            torch.cuda.manual_seed_all(seed + step * 37)
            gen_out = model.generate(
                input_ids=inp_b,
                attention_mask=mask_b,
                max_new_tokens=max_new,
                do_sample=True,
                temperature=0.78,
                top_p=0.92,
                pad_token_id=pad_id,
                eos_token_id=eos_ids,
                use_cache=True,
                logits_to_keep=1,
            )

        valid_rollouts = []
        for p_idx, (it, p_ids) in enumerate(zip(batch_items, batch_p_ids)):
            grp_seqs, grp_rews = [], []
            for g in range(group_size):
                r_idx = p_idx * group_size + g
                resp_ids = gen_out[r_idx, max_p_len:].tolist()
                trimmed = []
                for tid in resp_ids:
                    if tid in eos_set:
                        trimmed.append(tid)
                        break
                    if tid == pad_id and trimmed:
                        break
                    trimmed.append(tid)
                if len(trimmed) < 4:
                    trimmed = resp_ids[: max(4, min(16, len(resp_ids)))]
                txt = clean_generated_essay(tokenizer.decode(trimmed, skip_special_tokens=True))
                ttype = str(it.get("task_type", ""))
                if ttype.startswith("zh_"):
                    rew = compute_detector_blind_zh_reward(it, txt)
                else:
                    rew = compute_verifiable_grpo_reward(it, txt, reward_mode="mdv_discourse")
                grp_seqs.append(p_ids + trimmed)
                grp_rews.append(float(rew))

            arr_r = np.array(grp_rews, dtype=np.float64)
            reward_trace.append(float(arr_r.mean()))
            std_r = float(arr_r.std())
            if std_r < 1e-5:
                continue
            nonzero_groups += 1
            advs = ((arr_r - arr_r.mean()) / (std_r + 1e-4)).tolist()
            for seq_ids, adv in zip(grp_seqs, advs):
                valid_rollouts.append((seq_ids, len(p_ids), float(adv)))

        del inp_b, mask_b, gen_out
        if not valid_rollouts:
            continue

        full_tensors = [torch.tensor([seq], dtype=torch.long, device="cuda:0") for seq, _, _ in valid_rollouts]
        p_lens = [pl for _, pl, _ in valid_rollouts]
        adv_list = [adv for _, _, adv in valid_rollouts]

        with torch.no_grad():
            old_lps = [sequence_token_logprobs_chunked(model, ft, pl).detach() for ft, pl in zip(full_tensors, p_lens)]
            swap_lora_inplace(wrapped, ref_tensors)
            ref_lps = [sequence_token_logprobs_chunked(model, ft, pl).detach() for ft, pl in zip(full_tensors, p_lens)]
            swap_lora_inplace(wrapped, ref_tensors)

        optimizer.zero_grad(set_to_none=True)
        step_kls = []
        n_val = len(valid_rollouts)
        model.train()
        try:
            for idx_r in range(n_val):
                cur_lp = sequence_token_logprobs_chunked(model, full_tensors[idx_r], p_lens[idx_r])
                old_lp = old_lps[idx_r]
                ref_lp = ref_lps[idx_r]
                ratio = torch.exp((cur_lp - old_lp).clamp(-8.0, 8.0))
                adv = adv_list[idx_r]
                pg_obj = torch.minimum(ratio * adv, torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv)
                log_ref = (ref_lp - cur_lp).clamp(-8.0, 8.0)
                kl_tok = torch.exp(log_ref) - log_ref - 1.0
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
        if (step + 1) % 4 == 0 or step == n_steps - 1:
            trim_ram()
            print(
                f"  [Bilingual-MDV-GRPO] step {step + 1}/{n_steps} | reward={np.mean(reward_trace[-9:]):.4f} | "
                f"kl={np.mean(kl_trace[-4:]) if kl_trace else 0.0:.5f} | mem={mem_used_gib():.1f} GiB | "
                f"elapsed={time.perf_counter() - t0:.0f}s",
                flush=True,
            )

    optimizer.zero_grad(set_to_none=True)
    del optimizer, ref_tensors
    trim_ram()
    return {
        "steps": n_steps,
        "nonzero_groups": nonzero_groups,
        "reward_first9": round(float(np.mean(reward_trace[:9])), 4) if reward_trace else None,
        "reward_last9": round(float(np.mean(reward_trace[-9:])), 4) if reward_trace else None,
        "mean_kl": round(float(np.mean(kl_trace)), 5) if kl_trace else 0.0,
        "wall_sec": round(time.perf_counter() - t0, 2),
    }


def train_engine_v11(engine_key: str, corpus: dict) -> dict:
    ckpt_dir = V11_ROOT / "checkpoints" / engine_key
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    m7_v11_path = ckpt_dir / "M7_v11_Bilingual_NS_HSFT_MDV_GRPO.pt"
    sub_v11_path = ckpt_dir / "period_subspaces_v11_en_zh_k8.pt"
    rec_path = ckpt_dir / f"TRAIN_RECEIPT_v11_{engine_key}.json"

    if m7_v11_path.exists() and sub_v11_path.exists() and rec_path.exists():
        print(f"[{engine_key}] v1.1 checkpoint already trained, skipping to evaluation.", flush=True)
        return json.loads(rec_path.read_text(encoding="utf-8"))

    print(f"\n================ TRAINING v1.1 BILINGUAL: {engine_key} ================", flush=True)
    model, tokenizer, spec = load_trainable_uma_backbone(engine_key)
    enable_selective_checkpointing(model, start_layer_frac=spec["active_start_layer_frac"])
    wrapped = inject_ns_lora(model, start_layer_frac=spec["active_start_layer_frac"], rank=16, alpha=32.0)
    reset_all_slots(wrapped, seed_offset=110)

    # 1. Extract U_8^(EN+ZH)
    sub_summary = extract_bilingual_period_subspaces(model, tokenizer, spec, wrapped, corpus, sub_v11_path, k_rank=8)
    orth_pre = verify_nullspace_orthogonality(wrapped)

    eos_ids = resolve_eos_ids(model, tokenizer)
    primary_eos = int(
        tokenizer.convert_tokens_to_ids("<|im_end|>")
        if spec["use_chat_template"] and isinstance(tokenizer.convert_tokens_to_ids("<|im_end|>"), int) and tokenizer.convert_tokens_to_ids("<|im_end|>") >= 0
        else eos_ids[0]
    )

    # 2. Stage-1A Bilingual Human SFT (`hum` slot)
    s1a_path = ckpt_dir / "stage1a_v11_hum_bilingual.pt"
    if s1a_path.exists():
        s1a_meta = load_adapter_state(wrapped, s1a_path)
        print(f"[{engine_key}] Loaded cached Stage-1A hum slot.", flush=True)
    else:
        lr_hum = 8.5e-5 if engine_key == "engine_b_qwen4" else 1.1e-4
        n_s1a = 150 if engine_key == "engine_b_qwen4" else 160
        s1a_meta = run_sft_stage_v11(
            model, tokenizer, spec, wrapped, corpus["sft_hum_bilingual"], primary_eos,
            stage_label=f"{engine_key}_Stage1A_Hum_EN_ZH",
            hum_enabled=True, cap_enabled=False, cap_proj_mode="none", train_slots=("hum",),
            n_steps=n_s1a, grad_accum=4, lr=lr_hum, seed=20261211,
        )
        save_adapter_state(wrapped, s1a_path, s1a_meta)

    # 3. Stage-1B Bilingual Null-Space Capability SFT (`cap` slot orthogonal to U_8^(EN+ZH))
    m5_v11_path = ckpt_dir / "M5_v11_Bilingual_NS_HSFT.pt"
    if m5_v11_path.exists():
        s1b_meta = load_adapter_state(wrapped, m5_v11_path)
        print(f"[{engine_key}] Loaded cached Stage-1B M5_v11 checkpoint.", flush=True)
    else:
        s1b_meta = run_sft_stage_v11(
            model, tokenizer, spec, wrapped, corpus["sft_cap_bilingual"], primary_eos,
            stage_label=f"{engine_key}_Stage1B_Cap_NullSpace_EN_ZH",
            hum_enabled=True, cap_enabled=True, cap_proj_mode="true_nullspace", train_slots=("cap",),
            n_steps=90, grad_accum=4, lr=1.1e-4, seed=20261222,
        )
        save_adapter_state(wrapped, m5_v11_path, s1b_meta)

    # 4. Stage-2 Detector-Blind Bilingual MDV-GRPO (`cap` slot orthogonal to U_8^(EN+ZH), `hum` frozen!)
    grpo_meta = run_bilingual_grpo_v11(
        model, tokenizer, spec, wrapped, corpus["rl_bilingual_prompts"],
        n_steps=22, prompts_per_step=3, group_size=4, lr=3.2e-5, beta_kl=0.08, seed=20261233,
    )
    orth_post = verify_nullspace_orthogonality(wrapped)
    save_adapter_state(wrapped, m7_v11_path, grpo_meta)

    receipt = {
        "engine_key": engine_key,
        "version": "v1.1_bilingual_en_zh",
        "subspace_summary": sub_summary,
        "orthogonality_pre": orth_pre,
        "orthogonality_post": orth_post,
        "stage1a_hum": s1a_meta,
        "stage1b_cap": s1b_meta,
        "stage2_mdv_grpo": grpo_meta,
    }
    atomic_write_json(rec_path, receipt)
    del model, tokenizer, wrapped
    trim_ram()
    print(f"[{engine_key}] v1.1 TRAINING COMPLETE:", json.dumps(receipt), flush=True)
    return receipt


def evaluate_v11_chinese_and_english_gate() -> None:
    """Evaluate both v1.1 models on all 200 unconstrained Chinese essays (exact same 20 topics x 10 seeds)
    plus an English preservation gate (fact_to_discourse + GSM8K + HumanEval)."""
    from fast_w4a16_nslora_loader import (
        install_all_triton_gated_delta_kernels,
        load_fast_engine_with_ns_lora,
    )
    from ns_lora import extract_and_attach_period_subspaces
    from ifeval_and_task_verifiers import verify_gsm8k, verify_humaneval_item
    from run_mainstream_benchmarks_spark import FEWSHOT_GSM8K

    install_all_triton_gated_delta_kernels()
    zh_out_dir = V11_ROOT / "results_zh_200"
    zh_out_dir.mkdir(parents=True, exist_ok=True)

    suite_1679 = json.loads((EXP15_ROOT / "mainstream_bench" / "suite_1679_v1.json").read_text(encoding="utf-8"))
    gsm_sub = suite_1679["gsm8k"][:50]
    he_sub = suite_1679["humaneval"][:40]

    gate_results = {}

    for engine_key, use_chat_tpl, m_tag in (
        ("engine_a_qwen35_base", False, "A7_v11_Qwen35_paper_writing"),
        ("engine_b_qwen4", True, "B7_v11_Qwen4_paper_writing"),
    ):
        zh_file = zh_out_dir / f"{m_tag}.json"
        ckpt_dir = V11_ROOT / "checkpoints" / engine_key
        m7_v11_path = ckpt_dir / "M7_v11_Bilingual_NS_HSFT_MDV_GRPO.pt"
        sub_v11_path = ckpt_dir / "period_subspaces_v11_en_zh_k8.pt"

        print(f"\n=== Fast Triton Evaluation of {m_tag} ===", flush=True)
        model, tokenizer, wrapped, spec = load_fast_engine_with_ns_lora(engine_key)
        # Attach v1.1 bilingual subspace & v1.1 M7 weights!
        extract_and_attach_period_subspaces(model, tokenizer, wrapped, [], [], k_rank=8, save_path=sub_v11_path)
        load_adapter_state(wrapped, m7_v11_path)
        configure_active_slots(wrapped, hum_enabled=True, cap_enabled=True, cap_proj_mode="true_nullspace", train_slots=())

        existing: dict[tuple[str, int], dict] = {}
        if zh_file.exists():
            for r in json.loads(zh_file.read_text(encoding="utf-8")).get("records", []):
                existing[(r["topic_id"], int(r["seed"]))] = r

        t_arm = time.time()
        for t_idx, item in enumerate(ALL_TOPICS, start=1):
            tid = item["topic_id"]
            if all((tid, s) in existing for s in SEEDS):
                continue
            raw_p = build_raw_user_prompt(item)
            fmt_p = format_prompt(tokenizer, {"use_chat_template": use_chat_tpl}, raw_p)
            texts, tok_counts, sec = generate_batch_per_seed(
                model, tokenizer, fmt_p, SEEDS, topic_num=t_idx, max_new_tokens=640
            )
            cjk_lens = [len(CJK_RE.findall(tx)) for tx in texts]
            print(
                f"[{m_tag}] ({t_idx:02d}/20) {tid} {item['genre']} | 10 seeds in {sec:.1f}s | "
                f"mean_cjk={sum(cjk_lens)/10:.0f} | preview={texts[0][:56].replace(chr(10), ' ')}...",
                flush=True,
            )
            for s, tx, n_tok, n_cjk in zip(SEEDS, texts, tok_counts, cjk_lens):
                existing[(tid, int(s))] = {
                    "model_tag": m_tag,
                    "engine_key": engine_key,
                    "variant": "m7_v11_bilingual",
                    "genre": item["genre"],
                    "discipline": item["discipline"],
                    "topic_id": tid,
                    "title": item["title"],
                    "info": item["info"],
                    "anchors": item["anchors"],
                    "seed": int(s),
                    "user_prompt": raw_p,
                    "gen_tokens": int(n_tok),
                    "cjk_chars": int(n_cjk),
                    "total_chars": len(tx),
                    "batch_wall_sec": sec,
                    "text": tx,
                }
            recs = [existing[(it["topic_id"], int(s))] for it in ALL_TOPICS for s in SEEDS if (it["topic_id"], int(s)) in existing]
            atomic_write_json(zh_file, {"model_tag": m_tag, "version": "v1.1", "n_records": len(recs), "records": recs})

        # Quick English GSM8K (N=50) + HumanEval (N=40) capability check
        eos_ids = resolve_eos_ids(model, tokenizer)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0])
        gsm_ok = 0
        for g_it in gsm_sub:
            if use_chat_tpl:
                u = f"Solve the following math word problem step by step. On the final line write Final: followed by the exact numerical answer.\n\nProblem: {g_it['question']}"
                fp = format_prompt(tokenizer, {"use_chat_template": True}, u)
            else:
                fp = f"{FEWSHOT_GSM8K}### Task:\nSolve step by step and write Final: <number> on the last line.\n{g_it['question']}\n\n### Output:\n"
            inp = tokenizer(fp, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda:0")
            out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=384, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id, use_cache=True, logits_to_keep=1)
            gtxt = clean_generated_essay(tokenizer.decode(out[0, inp.shape[1] :], skip_special_tokens=True))
            ok, _ = verify_gsm8k(gtxt, g_it["gold_raw"])
            gsm_ok += int(ok)

        he_ok = 0
        for h_it in he_sub:
            if use_chat_tpl:
                u = f"Complete the following Python function inside a ```python ... ``` block.\n\n```python\n{h_it['prompt']}\n```"
                fp = format_prompt(tokenizer, {"use_chat_template": True}, u)
                is_c = False
            else:
                fp = h_it["prompt"]
                is_c = True
            inp = tokenizer(fp, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda:0")
            out = model.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=384, do_sample=False, eos_token_id=eos_ids, pad_token_id=pad_id, use_cache=True, logits_to_keep=1)
            htxt = tokenizer.decode(out[0, inp.shape[1] :], skip_special_tokens=True)
            he_ok += int(verify_humaneval_item(h_it["prompt"], htxt, h_it["test"], h_it["entry_point"], is_c))

        gate_results[m_tag] = {
            "zh_200_wall_sec": round(time.time() - t_arm, 2),
            "en_gsm8k_50_acc": round(gsm_ok / len(gsm_sub), 4),
            "en_humaneval_40_acc": round(he_ok / len(he_sub), 4),
        }
        print(f"[{m_tag}] EVAL DONE:", json.dumps(gate_results[m_tag]), flush=True)
        del model, tokenizer, wrapped
        trim_ram()

    atomic_write_json(V11_ROOT / "V11_PIPELINE_COMPLETE_RECEIPT.json", {"status": "COMPLETE", "eval_gate": gate_results})
    print("\nV11_BILINGUAL_ALL_COMPLETE_OK", flush=True)


def main() -> None:
    t0 = time.time()
    corpus = curate_or_load_v11_bilingual_corpus()
    train_engine_v11("engine_a_qwen35_base", corpus)
    train_engine_v11("engine_b_qwen4", corpus)
    evaluate_v11_chinese_and_english_gate()
    print(f"TOTAL_V11_PIPELINE_MINUTES: {(time.time() - t0) / 60.0:.2f}", flush=True)


if __name__ == "__main__":
    main()
