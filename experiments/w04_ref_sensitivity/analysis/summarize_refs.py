"""第四周参考音频实验的汇总：周报表 1～表 3 的全部数值。

输入 results/eval/（GPU 运行产物，非音频部分）。输出 results/summary_refs.json，并打印表格。
口径：参考 r1~r3 合并（r0 只做复现检验）；3 名说话人合并；Δ 为同说话人、同参考、同一句与零样本的配对差值；
95% 置信区间为句子级 bootstrap 4000 次（seed 1234，按本脚本的调用顺序消耗随机数）。
运行：python experiments/w04_ref_sensitivity/analysis/summarize_refs.py
"""
import json, os, sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from fewshot_tts.refeval import load, micro, paired_ci, pairs

EVAL = os.path.join(HERE, "..", "results", "eval")
R = load(EVAL, with_real=True)
rng = np.random.default_rng(1234)
ZS = "gsv-v4_zeroshot"; LORA = {k: f"gsv-v4_lora{k}-ep8" for k in ("1min", "5min", "30min")}
SPK = ["SSB0005", "SSB0609", "SSB0149"]; RND = ("r1", "r2", "r3")
SIMK = ["wavlm_prompt", "eres2netv2_prompt", "ecapa_prompt", "wavlm_cent", "eres2netv2_cent"]
out = {}


def utts(mod, sset="test", refs=RND, spks=SPK):
    return [u for (m, s, ss, r), U in R.items() if m == mod and ss == sset and r in refs and s in spks for u in U]


# ---------- 表 1：测试集，零样本与三档 LoRA ----------
T1 = {}
for name, mod in [("零样本", ZS)] + [(f"LoRA {k}", m) for k, m in LORA.items()] + [("真人录音", "real-recording")]:
    U = utts(mod)
    row = {"n": len(U), "cer_p": round(micro(U), 2), **{k: round(float(np.mean([u[k] for u in U])), 4) for k in SIMK}}
    if mod.startswith("gsv-v4_lora"):
        row["delta"] = paired_ci(pairs(R, mod, ZS, refs=RND), SIMK, rng=rng)
    T1[name] = row
out["table1_test"] = T1

# ---------- 表 2：难例集 ----------
T2 = {}
for name, mod in [("零样本", ZS), ("LoRA 5min", LORA["5min"]), ("LoRA 30min", LORA["30min"])]:
    U = utts(mod, "hard")
    row = {"n": len(U), "cer_p": round(micro(U), 2), "wavlm_prompt": round(float(np.mean([u["wavlm_prompt"] for u in U])), 4)}
    if mod != ZS:
        row["delta"] = paired_ci(pairs(R, mod, ZS, sets=("hard",)), ["wavlm_prompt"], rng=rng)
        row["delta_by_ref"] = {r: paired_ci(pairs(R, mod, ZS, sets=("hard",), refs=(r,)), [], rng=rng)["cer_p"] for r in RND}
        row["delta_by_spk_ref"] = {f"{s}-{r}": paired_ci(pairs(R, mod, ZS, spks=[s], sets=("hard",), refs=(r,)), [], rng=rng)["cer_p"][0]
                                   for s in SPK for r in RND}
    T2[name] = row
out["table2_hard"] = T2

# ---------- 表 3：逐说话人（亮点二） ----------
T3 = {}
for s in SPK:
    real = utts("real-recording", spks=[s]); zs = utts(ZS, spks=[s])
    row = {"gap_zs_to_real_cent": round(float(np.mean([u["wavlm_cent"] for u in real]) - np.mean([u["wavlm_cent"] for u in zs])), 4)}
    for k, m in LORA.items():
        row[k] = paired_ci(pairs(R, m, ZS, spks=[s]), ["wavlm_prompt", "wavlm_cent"], cer_keys=(), rng=rng)
        row[k + "_r0"] = paired_ci(pairs(R, m, ZS, spks=[s], refs=("r0",)), ["wavlm_prompt"], cer_keys=(), rng=rng)["wavlm_prompt"][0]
    # 按参考：零样本离真人的差距（声纹中心口径）与 5 分钟 LoRA 的提升
    row["by_ref"] = {}
    for r in ("r0",) + RND:
        zr = utts(ZS, refs=(r,), spks=[s]); rr = utts("real-recording", refs=(r,), spks=[s])
        g = float(np.mean([u["wavlm_cent"] for u in rr]) - np.mean([u["wavlm_cent"] for u in zr]))
        d = float(np.mean([a["wavlm_cent"] - b["wavlm_cent"] for a, b in pairs(R, LORA["5min"], ZS, spks=[s], refs=(r,))]))
        row["by_ref"][r] = {"gap": round(g, 4), "gain_5min": round(d, 4)}
    T3[s] = row
gaps = [v["by_ref"][r]["gap"] for v in T3.values() for r in RND]; gains = [v["by_ref"][r]["gain_5min"] for v in T3.values() for r in RND]
out["table3_by_speaker"] = T3
out["gap_gain_corr_r1r3"] = round(float(np.corrcoef(gaps, gains)[0, 1]), 3)

# ---------- 参考音频造成的波动：同一系统换参考，测试集 WavLM 的极差 ----------
spread = {}
for name, mod in [("零样本", ZS)] + [(f"LoRA {k}", m) for k, m in LORA.items()]:
    per = []
    for s in SPK:
        v = [np.mean([u["wavlm_prompt"] for u in utts(mod, refs=(r,), spks=[s])]) for r in RND]
        per.append(max(v) - min(v))
    spread[name] = round(float(np.mean(per)), 4)
out["ref_spread_wavlm_prompt"] = spread

# ---------- r0：第三周参考的重跑 ----------
out["r0_test"] = {name: {"cer_p": round(micro(utts(mod, refs=("r0",))), 2),
                         "wavlm_prompt": round(float(np.mean([u["wavlm_prompt"] for u in utts(mod, refs=("r0",))])), 4)}
                  for name, mod in [("零样本", ZS)] + [(f"LoRA {k}", m) for k, m in LORA.items()]}

json.dump(out, open(os.path.join(HERE, "..", "results", "summary_refs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

f = lambda t: f"{t[0]:+.3f} ({t[1][0]:+.3f}, {t[1][1]:+.3f})"
g = lambda t: f"{t[0]:+.2f} ({t[1][0]:+.2f}, {t[1][1]:+.2f})"
print("表1 测试集（r1~r3，3 人）")
for k, v in T1.items():
    d = v.get("delta")
    print(f"  {k:10s} n={v['n']:4d} CER {v['cer_p']:5.2f}  WavLM {v['wavlm_prompt']:.3f}",
          "" if not d else f"ΔCER {g(d['cer_p'])}  ΔWavLM {f(d['wavlm_prompt'])}  ΔERes2Net {f(d['eres2netv2_prompt'])}  ΔECAPA {f(d['ecapa_prompt'])}  ΔWavLM中心 {f(d['wavlm_cent'])}")
print("表2 难例集")
for k, v in T2.items():
    d = v.get("delta")
    print(f"  {k:10s} n={v['n']:4d} CER {v['cer_p']:5.2f}", "" if not d else f"ΔCER {g(d['cer_p'])} ΔWavLM {f(d['wavlm_prompt'])} 按参考 {v['delta_by_ref']}")
    if d: print("    逐人逐参考 ΔCER:", v["delta_by_spk_ref"])
print("表3 逐说话人")
for s, v in T3.items():
    print(f"  {s} 零样本距真人(中心) {v['gap_zs_to_real_cent']:+.3f}", {k: f(v[k]['wavlm_prompt']) for k in LORA}, "r0:", {k: v[k + '_r0'] for k in LORA})
    print("     按参考 gap/gain5:", v["by_ref"])
print("差距与提升的相关（9 个说话人×参考）:", out["gap_gain_corr_r1r3"])
print("换参考的 WavLM 极差（3 人平均）:", spread)
print("r0 重跑:", out["r0_test"])
