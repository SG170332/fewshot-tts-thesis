"""第四周周报图 1、图 2（读 results/summary_refs.json，先运行 summarize_refs.py）。

图 1：LoRA 相对零样本的配对差值随数据量变化。(a) 三种说话人嵌入的相似度差值；(b) Paraformer CER 差值，测试集与难例集。
图 2：零样本合成与真人录音的差距（声纹中心口径）与 5 分钟 LoRA 的提升，3 名说话人 × 3 条参考。
运行：python experiments/w04_ref_sensitivity/analysis/plot_refs.py
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
from fewshot_tts.plotting import COLORS, MARKERS, use_paper_style

plt = use_paper_style()
S = json.load(open(os.path.join(HERE, "..", "results", "summary_refs.json"), encoding="utf-8"))
FIG = os.path.join(HERE, "..", "..", "..", "docs", "weekly", "figures")
os.makedirs(FIG, exist_ok=True)
KS = ["1min", "5min", "30min"]; X = [0, 1, 2]; XL = ["1 分钟", "5 分钟", "30 分钟"]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9))
for i, (k, lab) in enumerate([("wavlm_prompt", "WavLM"), ("eres2netv2_prompt", "ERes2NetV2"), ("ecapa_prompt", "ECAPA")]):
    m = [S["table1_test"][f"LoRA {s}"]["delta"][k][0] for s in KS]
    lo = [m[j] - S["table1_test"][f"LoRA {s}"]["delta"][k][1][0] for j, s in enumerate(KS)]
    hi = [S["table1_test"][f"LoRA {s}"]["delta"][k][1][1] - m[j] for j, s in enumerate(KS)]
    a.errorbar([x + (i - 1) * 0.08 for x in X], m, yerr=[lo, hi], color=COLORS[i], marker=MARKERS[i], ms=4, capsize=2.5, lw=1, label=lab)
a.axhline(0, color="0.5", lw=0.6, ls="--")
a.set_xticks(X, XL); a.set_ylabel("相似度差值 ΔSIM"); a.set_title("(a) 音色相似度", fontsize=10.5); a.legend(fontsize=9)

t = [S["table1_test"][f"LoRA {s}"]["delta"]["cer_p"] for s in KS]
a2 = [m[0] for m in t]; e2 = [[v[0] - v[1][0] for v in t], [v[1][1] - v[0] for v in t]]
b.errorbar([x - 0.06 for x in X], a2, yerr=e2, color="k", marker="o", ms=4, capsize=2.5, lw=1, label="测试集")
h = [None, S["table2_hard"]["LoRA 5min"]["delta"]["cer_p"], S["table2_hard"]["LoRA 30min"]["delta"]["cer_p"]]
b.errorbar([1.06, 2.06], [h[1][0], h[2][0]], yerr=[[h[j][0] - h[j][1][0] for j in (1, 2)], [h[j][1][1] - h[j][0] for j in (1, 2)]],
           color=COLORS[1], marker="s", ms=4, capsize=2.5, lw=1, label="难例集")
b.axhline(0, color="0.5", lw=0.6, ls="--")
b.set_xticks(X, XL); b.set_ylabel("CER 差值（百分点）"); b.set_title("(b) 字错误率", fontsize=10.5); b.legend(fontsize=9, loc="upper left")
fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(os.path.join(FIG, f"w04_fig1_delta_vs_data.{ext}"), bbox_inches="tight")

fig, ax = plt.subplots(figsize=(3.6, 2.9))
for i, (s, v) in enumerate(S["table3_by_speaker"].items()):
    pts = [(v["by_ref"][r]["gap"], v["by_ref"][r]["gain_5min"]) for r in ("r1", "r2", "r3")]
    ax.scatter(*zip(*pts), color=COLORS[i], marker=MARKERS[i], s=22, label=s, zorder=3)
    r0 = v["by_ref"]["r0"]; ax.scatter([r0["gap"]], [r0["gain_5min"]], facecolors="none", edgecolors=COLORS[i], marker=MARKERS[i], s=22, zorder=3)
ax.set_xlabel("零样本与真人录音的差距"); ax.set_ylabel("5 分钟 LoRA 的提升")
ax.legend(fontsize=8.5, loc="upper left"); fig.tight_layout()
for ext in ("png", "pdf"): fig.savefig(os.path.join(FIG, f"w04_fig2_gap_vs_gain.{ext}"), bbox_inches="tight")
print("figures ->", FIG)
