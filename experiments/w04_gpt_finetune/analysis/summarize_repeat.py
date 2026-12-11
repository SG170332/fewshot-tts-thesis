"""第四周补齐实验的汇总（results/repeat）：

1. 固定种子重复实验：同一 Kaggle T4、seed=1234，GPT 全量、GPT LoRA（3 人 × 5 分钟）与 SoVITS LoRA（SSB0609 × 5 分钟）各训两次，
   逐张量比较权重；全量 GPT 另与第三周（Colab A100）权重比较。附每次训练的耗时与显存峰值。
2. 冻结 GPT 的 1 分钟档（3 人 × r1~r3，测试集）：与零样本、全量 GPT 配对比较。
3. GPT LoRA（lr 1e-4）扩到 3 人：SSB0609 取 round2，SSB0005、SSB0149 取本次；与零样本、全量、冻结配对比较（测试集与难例集）。
4. 串行 RTF。
5. 任务书口径（Whisper large-v3 CER、ECAPA SECS）：冻结 GPT、GPT LoRA 两次运行补算的结果，以及本次运行。
运行：python experiments/w04_gpt_finetune/analysis/summarize_repeat.py
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from fewshot_tts.refeval import load, micro, paired_ci, pairs

RES = os.path.join(HERE, "..", "results")
REFS = os.path.join(ROOT, "experiments", "w04_ref_sensitivity", "results", "eval")
R = dict(load(REFS))
for d in ("freeze", "gpt_lora", "repeat"):
    e = os.path.join(RES, d, "eval")
    if os.path.exists(e):
        for k, U in load(e).items():
            if d == "freeze" and not k[0].endswith("frzgpt"): continue        # 冻结实验里的 r1 重跑对照不参与
            R[k] = U
rng = np.random.default_rng(1234)
ZS = "gsv-v4_zeroshot"; SPKS = ("SSB0005", "SSB0609", "SSB0149"); RND = ("r1", "r2", "r3")
out = {}

# 1. 固定种子
out["repeat_check"] = json.load(open(os.path.join(RES, "repeat", "repeat_check.json"), encoding="utf-8"))
TM = json.load(open(os.path.join(RES, "repeat", "train_metrics.json"), encoding="utf-8"))
out["train"] = {k: {x: v.get(x) for x in ("elapsed_sec", "peak_vram_mib", "peak_alloc_mib", "lora_params", "updates")} for k, v in TM.items()}


def utts(mod, sset="test", spks=SPKS):
    return [u for (m, s, ss, r), U in R.items() if m == mod and ss == sset and r in RND and s in spks for u in U]


def row(mod, base, sset, spks=SPKS, keys=("wavlm_prompt", "eres2netv2_prompt", "ecapa_prompt")):
    P = pairs(R, mod, base, spks=spks, sets=(sset,))
    return paired_ci(P, list(keys), cer_keys=("p", "w"), rng=rng)


# 2. 冻结 GPT 1 分钟
full1, frz1 = "gsv-v4_lora1min-ep8", "gsv-v4_lora1min-ep8-frzgpt"
out["frz_1min"] = {"cer": {n: round(micro(utts(m)), 2) for n, m in (("零样本", ZS), ("全量GPT", full1), ("冻结GPT", frz1))},
                   "全量-零样本": row(full1, ZS, "test"), "冻结-零样本": row(frz1, ZS, "test"), "冻结-全量": row(frz1, full1, "test")}

# 3. GPT LoRA 三人
lora, full5, frz5 = "gsv-v4_lora5min-ep8-gptlora-lr1e-4", "gsv-v4_lora5min-ep8", "gsv-v4_lora5min-ep8-frzgpt"
L = {}
for sset in ("test", "hard"):
    T = {"cer": {n: round(micro(utts(m, sset)), 2) for n, m in (("零样本", ZS), ("全量GPT", full5), ("冻结GPT", frz5), ("LoRA", lora))}}
    for name, a, b in (("全量-零样本", full5, ZS), ("冻结-零样本", frz5, ZS), ("LoRA-零样本", lora, ZS), ("LoRA-全量", lora, full5)):
        T[name] = row(a, b, sset)
        T[name + "_按人"] = {s: row(a, b, sset, spks=(s,))["cer_p"] for s in SPKS}
    L[sset] = T
out["gpt_lora_3spk"] = L

# 4. RTF
p = os.path.join(RES, "repeat", "rtf_serial.json")
out["rtf"] = json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
json.dump(out, open(os.path.join(RES, "summary_repeat.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

f = lambda t: f"{t[0]:+.3f} ({t[1][0]:+.3f}, {t[1][1]:+.3f})"
g = lambda t: f"{t[0]:+.2f} ({t[1][0]:+.2f}, {t[1][1]:+.2f})"
print("== 固定种子"); [print(" ", k, {x: v[x] for x in ("tensors", "identical_tensors", "max_abs_diff")}) for k, v in out["repeat_check"].items()]
print("== 训练开销"); [print(" ", k, v) for k, v in out["train"].items()]


def show(d):
    s = f"ΔCER(Paraformer) {g(d['cer_p'])}"
    if "cer_w" in d: s += f"  ΔCER(Whisper) {g(d['cer_w'])}"
    return s + f"  ΔWavLM {f(d['wavlm_prompt'])}  ΔERes2Net {f(d['eres2netv2_prompt'])}  ΔECAPA {f(d['ecapa_prompt'])}  n={d['n_pairs']}"


print("== 冻结 GPT 1min  CER", out["frz_1min"]["cer"])
for c in ("全量-零样本", "冻结-零样本", "冻结-全量"): print(f"  {c}: {show(out['frz_1min'][c])}")
for sset in ("test", "hard"):
    print(f"== GPT LoRA 三人 {sset}  CER", L[sset]["cer"])
    for c in ("全量-零样本", "冻结-零样本", "LoRA-零样本", "LoRA-全量"):
        print(f"  {c}: {show(L[sset][c])}"); print("     按人 ΔCER:", L[sset][c + "_按人"])
print("== RTF", out["rtf"])
