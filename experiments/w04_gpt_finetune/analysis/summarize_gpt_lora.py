"""第四周 GPT LoRA 跑通验证的汇总：周报表 7、表 8。

SSB0609、5 分钟档，参考 r1~r3，测试集 50 句与难例集 hard30。GPT 的四种处理方式（SoVITS 都用第三周的 5 分钟 LoRA）：
  全量（第三周权重，结果取自参考音频实验）、冻结（冻结 GPT 实验）、LoRA 学习率 1e-4 与 1e-3（本实验）。
另读训练记录：可训练参数、训练耗时、显存峰值、每次更新的 loss；以及固定种子重训全量 GPT 与第三周权重的比较。
运行：python experiments/w04_gpt_finetune/analysis/summarize_gpt_lora.py
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
from fewshot_tts.refeval import load, micro, paired_ci, pairs

RES = os.path.join(HERE, "..", "results")
R = dict(load(os.path.join(ROOT, "experiments", "w04_ref_sensitivity", "results", "eval")))
R.update(load(os.path.join(RES, "freeze", "eval")) if os.path.exists(os.path.join(RES, "freeze", "eval")) else {})
R.update(load(os.path.join(RES, "gpt_lora", "eval")))
SPK, K = "SSB0609", "5min"; ZS = "gsv-v4_zeroshot"
SYS = {"全量 GPT": f"gsv-v4_lora{K}-ep8", "冻结 GPT": f"gsv-v4_lora{K}-ep8-frzgpt",
       "LoRA lr 1e-4": f"gsv-v4_lora{K}-ep8-gptlora-lr1e-4", "LoRA lr 1e-3": f"gsv-v4_lora{K}-ep8-gptlora-lr1e-3"}
rng = np.random.default_rng(1234); out = {"systems": {}}


def utts(mod, sset):
    return [u for (m, s, ss, r), U in R.items() if m == mod and s == SPK and ss == sset and r in ("r1", "r2", "r3") for u in U]


for name, mod in [("零样本", ZS)] + list(SYS.items()):
    if not utts(mod, "test"): continue
    row = {"cer_test": round(micro(utts(mod, "test")), 2), "cer_hard": round(micro(utts(mod, "hard")), 2) if utts(mod, "hard") else None,
           "wavlm": round(float(np.mean([u["wavlm_prompt"] for u in utts(mod, "test")])), 4)}
    if mod != ZS:
        row["test_vs_zs"] = paired_ci(pairs(R, mod, ZS, spks=[SPK]), ["wavlm_prompt", "eres2netv2_prompt", "wavlm_cent"], rng=rng)
        if row["cer_hard"] is not None:
            row["hard_vs_zs"] = paired_ci(pairs(R, mod, ZS, spks=[SPK], sets=("hard",)), [], rng=rng)
    out["systems"][name] = row

TM = json.load(open(os.path.join(RES, "gpt_lora", "train_metrics.json"), encoding="utf-8"))
out["train"] = {k: {x: v.get(x) for x in ("elapsed_sec", "peak_vram_mib", "peak_alloc_mib", "lora_params", "base_params", "ratio",
                                          "updates", "lr", "loss_per_update")} for k, v in TM.items() if "s1" in k}
out["repro_full_gpt"] = json.load(open(os.path.join(RES, "gpt_lora", "repro_full_gpt.json"), encoding="utf-8"))
json.dump(out, open(os.path.join(RES, "summary_gpt_lora.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

f = lambda t: f"{t[0]:+.3f} ({t[1][0]:+.3f}, {t[1][1]:+.3f})"
g = lambda t: f"{t[0]:+.2f} ({t[1][0]:+.2f}, {t[1][1]:+.2f})"
for n, v in out["systems"].items():
    print(f"{n:14s} CER测试 {v['cer_test']:5.2f} 难例 {v['cer_hard']}  WavLM {v['wavlm']:.3f}",
          "" if "test_vs_zs" not in v else f"ΔCER测试 {g(v['test_vs_zs']['cer_p'])} ΔWavLM {f(v['test_vs_zs']['wavlm_prompt'])} ΔERes2Net {f(v['test_vs_zs']['eres2netv2_prompt'])}"
          + ("" if "hard_vs_zs" not in v else f" ΔCER难例 {g(v['hard_vs_zs']['cer_p'])}"))
for k, v in out["train"].items():
    print(k, {x: y for x, y in v.items() if x != "loss_per_update" and y is not None},
          "loss 首/末:", (v["loss_per_update"] or [None])[0], (v["loss_per_update"] or [None])[-1])
print("固定种子重训:", out["repro_full_gpt"])
