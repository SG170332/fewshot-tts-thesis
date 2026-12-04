"""第三周：周报表 4、表 5 与正文中的配对差值。

输入：results/round2_ssb0005/eval、results/round3_3spk/eval，以及 results/taskbook_eval/taskbook_metrics_week3{b,c}.json
输出：results/final_week3.json
键名：T|系统 测试集 3 人合并；H|系统 难例集 3 人合并；S5|系统 仅 SSB0005；
      D|test|数据量|epN 测试集上相对零样本的配对差；D|ep8vs2|数据量 8 对 2 epoch；D|hard|数据量 难例集配对差
指标：p=Paraformer CER，q=Qwen3-ASR CER，w=Whisper CER（均为 %），sim=WavLM SIM，secs=ECAPA SECS，utmos；*_ci 为 95% 置信区间
用法：python experiments/w03_data_amount/analysis/summarize.py
"""
import json, os

import numpy as np

from fewshot_tts import results
from fewshot_tts.stats import Bootstrap

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
EVAL_DIRS = [os.path.join(RES, "round2_ssb0005", "eval"), os.path.join(RES, "round3_3spk", "eval")]
TASKBOOK = [os.path.join(RES, "taskbook_eval", f"taskbook_metrics_week3{t}.json") for t in "bc"]
SPK = {"ssb0005": "ssb0005-test30", "ssb0609": "ssb0609-test50", "ssb0149": "ssb0149-test50"}
HARD = {s: f"{s}-hard30" for s in SPK}
SUBS = ["1min", "5min", "30min"]

ALL = results.load(EVAL_DIRS, TASKBOOK)
bs = Bootstrap(seed=1234, n_boot=4000)
OUT = {}


def pool(dsmap, mod):
    return [u for ds in dsmap.values() if (ds, mod) in ALL for u in ALL[(ds, mod)]["utts"]]


def row(name, dsmap, mod):
    U = pool(dsmap, mod); r = {"n": len(U)}
    for k in ["w", "p", "q", "sim", "secs", "utmos"]:
        if all(k in u or ("e_" + k) in u for u in U):
            m, ci = bs.ci(U, k); nd = 4 if k in ("sim", "secs") else 2
            r[k] = round(float(m), nd); r[k + "_ci"] = [round(float(c), nd) for c in ci]
    OUT[name] = r
    return r


def paired(dsmap, mod, base="gsv-v4_zeroshot"):
    pairs = []
    for ds in dsmap.values():
        A = {u["id"]: u for u in ALL[(ds, mod)]["utts"]}; Z = {u["id"]: u for u in ALL[(ds, base)]["utts"]}
        pairs += [(A[i], Z[i]) for i in A if i in Z]
    return bs.paired(pairs)


# 调用顺序决定随机数的消耗顺序，与 results/final_week3.json 的生成顺序一致，勿调换
print("== 表 4：测试集，3 人合并")
for name, mod in [("真人录音", "real-recording"), ("零样本", "gsv-v4_zeroshot")] + [(f"LoRA {k} ep{e}", f"gsv-v4_lora{k}-ep{e}") for k in SUBS for e in [2, 8]]:
    r = row("T|" + name, SPK, mod); print(name, {k: r.get(k) for k in ["n", "w", "p", "sim", "secs", "utmos"]})
print("== 表 5：难例集，3 人合并")
for name, mod in [("零样本", "gsv-v4_zeroshot"), ("LoRA 5min", "gsv-v4_lora5min-ep8"), ("LoRA 30min", "gsv-v4_lora30min-ep8")]:
    r = row("H|" + name, HARD, mod); print(name, {k: r.get(k) for k in ["n", "w", "p", "sim", "secs"]})
print("== SSB0005 单独")
for name, mod in [("零样本", "gsv-v4_zeroshot")] + [(f"{k} ep{e}", f"gsv-v4_lora{k}-ep{e}") for e in [2, 8] for k in SUBS] + [("第二周全量微调 5min", "gsv-v2_ft5min-w2")]:
    r = row("S5|" + name, {"ssb0005": "ssb0005-test30"}, mod); print(name, {k: r.get(k) for k in ["w", "p", "sim", "secs"]})
print("== 各说话人 SIM / SECS：真人录音、零样本、LoRA 8 epoch")
for s, ds in SPK.items():
    print(s, [(m, round(float(np.mean([u["sim"] for u in ALL[(ds, m)]["utts"]])), 3), round(float(np.mean([u["secs"] for u in ALL[(ds, m)]["utts"]])), 3))
              for m in ["real-recording", "gsv-v4_zeroshot", "gsv-v4_lora1min-ep8", "gsv-v4_lora5min-ep8", "gsv-v4_lora30min-ep8"]])
print("== 配对差值（相对零样本，同句同参考）")
for k in SUBS:
    for e in [2, 8]:
        OUT[f"D|test|{k}|ep{e}"] = r = paired(SPK, f"gsv-v4_lora{k}-ep{e}"); print("test", k, e, r)
for k in SUBS:
    OUT[f"D|ep8vs2|{k}"] = r = paired(SPK, f"gsv-v4_lora{k}-ep8", base=f"gsv-v4_lora{k}-ep2"); print("ep8 vs ep2", k, r)
for k in ["5min", "30min"]:
    OUT[f"D|hard|{k}"] = r = paired(HARD, f"gsv-v4_lora{k}-ep8"); print("hard", k, r)

out = os.path.join(RES, "final_week3.json")
json.dump(OUT, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("->", os.path.normpath(out))
