"""第三周：周报表 3：v4 零样本在 Seed-TTS-eval 常规集 200 句、难例集 100 句上的 CER 与 SIM（第一轮实验）。
CER 取 Paraformer 字级 micro 平均（paraformer_metrics.json），SIM 取排行榜口径的 WavLM SIM（leaderboard_scores.json）。

用法：python experiments/w03_data_amount/analysis/table3_baseline.py
"""
import json, os

E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "round1_baseline", "eval")
par = json.load(open(os.path.join(E, "paraformer_metrics.json"), encoding="utf-8"))
lb = json.load(open(os.path.join(E, "leaderboard_scores.json"), encoding="utf-8"))
print("| 模型 | test-zh CER (%) | test-zh SIM | test-hard CER (%) | test-hard SIM |")
cells = []
for ds in ["seedtts-zh-meta200", "seedtts-zh-hard100"]:
    cer = par[f"MODEL_gsv-v4_zeroshot_DATASET_{ds}.jsonl"]["cer_paraformer_micro"] * 100
    sim = lb[f"gsv/v4_zeroshot | {ds}"]["sim"] / 100
    cells += [f"{cer:.2f}", f"{sim:.3f}"]
print("| GPT-SoVITS v4 | " + " | ".join(cells) + " |")
