"""第四周冻结 GPT 对比的汇总：周报表 5、表 6 的全部数值。

三种 GPT 处理方式（SoVITS 都用第三周的 LoRA，8 epoch）：
  零样本     GPT 与 SoVITS 都是底模                     来自参考音频实验 experiments/w04_ref_sensitivity
  全量 GPT   GPT 全量微调（第三周）                     同上
  冻结 GPT   GPT 用底模                                  本实验 results/freeze/eval
对照：本实验用参考 r1 重新合成了“全量 GPT”的测试集（模型名加 -rerun），与参考音频实验逐句比较，检验跨运行的可复现性。
口径与参考音频实验相同：参考 r1~r3，3 名说话人合并；Δ 为同说话人、同参考、同一句的配对差值，句子级 bootstrap 95% 置信区间。
运行：python experiments/w04_gpt_finetune/analysis/summarize_freeze.py
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from fewshot_tts.refeval import load, micro, paired_ci, pairs

A = load(os.path.join(ROOT, "experiments", "w04_ref_sensitivity", "results", "eval"))
B = load(os.path.join(HERE, "..", "results", "freeze", "eval"))
R = dict(A)
for (mod, spk, sset, ref), U in B.items():
    R[(mod if mod.endswith("frzgpt") else mod + "-rerun", spk, sset, ref)] = U
rng = np.random.default_rng(1234)
ZS = "gsv-v4_zeroshot"; RND = ("r1", "r2", "r3")
SIMK = ["wavlm_prompt", "eres2netv2_prompt", "ecapa_prompt", "wavlm_cent"]
out = {}


def utts(mod, sset="test", refs=RND):
    return [u for (m, s, ss, r), U in R.items() if m == mod and ss == sset and r in refs for u in U]


for sset, keys in (("test", SIMK), ("hard", ["wavlm_prompt", "eres2netv2_prompt"])):
    T = {}
    for k in ("5min", "30min"):
        full, frz = f"gsv-v4_lora{k}-ep8", f"gsv-v4_lora{k}-ep8-frzgpt"
        T[k] = {"cer": {n: round(micro(utts(m, sset)), 2) for n, m in (("零样本", ZS), ("全量GPT", full), ("冻结GPT", frz))},
                "wavlm": {n: round(float(np.mean([u["wavlm_prompt"] for u in utts(m, sset)])), 4)
                          for n, m in (("零样本", ZS), ("全量GPT", full), ("冻结GPT", frz))},
                "全量-零样本": paired_ci(pairs(R, full, ZS, sets=(sset,)), keys, rng=rng),
                "冻结-零样本": paired_ci(pairs(R, frz, ZS, sets=(sset,)), keys, rng=rng),
                "冻结-全量": paired_ci(pairs(R, frz, full, sets=(sset,)), keys, rng=rng)}
        if sset == "hard":
            T[k]["冻结-全量_按参考"] = {r: paired_ci(pairs(R, frz, full, sets=("hard",), refs=(r,)), [], rng=rng)["cer_p"] for r in RND}
            T[k]["冻结-零样本_按参考"] = {r: paired_ci(pairs(R, frz, ZS, sets=("hard",), refs=(r,)), [], rng=rng)["cer_p"] for r in RND}
    out[sset] = T

# 跨运行可复现性：同一配置（全量 GPT + LoRA SoVITS）、同一参考 r1、同一种子，两次运行逐句比较
rep = {}
for k in ("5min", "30min"):
    P = pairs(R, f"gsv-v4_lora{k}-ep8-rerun", f"gsv-v4_lora{k}-ep8", refs=("r1",))
    rep[k] = {"n": len(P),
              "same_transcript": round(float(np.mean([a["e_p"] == b["e_p"] for a, b in P])), 3),
              "same_duration": round(float(np.mean([abs(a["dur"] - b["dur"]) < 1e-3 for a, b in P])), 3),
              "cer_run1": round(micro([b for a, b in P]), 2), "cer_run2": round(micro([a for a, b in P]), 2),
              "wavlm_run1": round(float(np.mean([b["wavlm_prompt"] for a, b in P])), 4),
              "wavlm_run2": round(float(np.mean([a["wavlm_prompt"] for a, b in P])), 4),
              "mean_abs_sentence_wavlm_diff": round(float(np.mean([abs(a["wavlm_prompt"] - b["wavlm_prompt"]) for a, b in P])), 4)}
out["rerun_r1"] = rep
json.dump(out, open(os.path.join(HERE, "..", "results", "summary_freeze.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

f = lambda t: f"{t[0]:+.3f} ({t[1][0]:+.3f}, {t[1][1]:+.3f})"
g = lambda t: f"{t[0]:+.2f} ({t[1][0]:+.2f}, {t[1][1]:+.2f})"
for sset in ("test", "hard"):
    print(f"== {sset}")
    for k, v in out[sset].items():
        print(f"  {k}: CER {v['cer']}  WavLM {v['wavlm']}")
        for c in ("全量-零样本", "冻结-零样本", "冻结-全量"):
            d = v[c]; print(f"    {c}: ΔCER {g(d['cer_p'])}  ΔWavLM {f(d['wavlm_prompt'])}  ΔERes2Net {f(d['eres2netv2_prompt'])}",
                           f" ΔECAPA {f(d['ecapa_prompt'])}  ΔWavLM中心 {f(d['wavlm_cent'])}" if "ecapa_prompt" in d else "")
        if sset == "hard": print("    冻结-全量 按参考:", v["冻结-全量_按参考"], " 冻结-零样本 按参考:", v["冻结-零样本_按参考"])
print("重跑:", rep)
