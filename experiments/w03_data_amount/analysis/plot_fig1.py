"""第三周：周报图 1，各说话人与 3 人合并，零样本 → LoRA 1/5/30 分钟（8 epoch）的 SIM 与 CER，右侧为真人录音。
SIM 为 WavLM SIM 的句均值；CER 为 Paraformer 字级 micro 平均。
输出：results/figures/fig1_data_amount.{png,pdf}
用法：python experiments/w03_data_amount/analysis/plot_fig1.py
"""
import os

import numpy as np

from fewshot_tts import results
from fewshot_tts.plotting import COLORS, MARKERS, use_paper_style
from fewshot_tts.stats import micro_cer

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
ALL = results.load([os.path.join(RES, "round2_ssb0005", "eval"), os.path.join(RES, "round3_3spk", "eval")])

SPK = [("SSB0005", "ssb0005-test30", "女"), ("SSB0609", "ssb0609-test50", "男"), ("SSB0149", "ssb0149-test50", "女")]
MODS = ["gsv-v4_zeroshot", "gsv-v4_lora1min-ep8", "gsv-v4_lora5min-ep8", "gsv-v4_lora30min-ep8"]


def metric(U, k):
    return np.mean([u["sim"] for u in U]) if k == "sim" else micro_cer(U, "p")


def val(ds, m, k): return metric(ALL[(ds, m)]["utts"], k)
def pooled(m, k): return metric([u for _, ds, _ in SPK for u in ALL[(ds, m)]["utts"]], k)


plt = use_paper_style()
x = np.arange(4); xg = 4.6
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
for ax, k, ylab in [(axes[0], "sim", "SIM"), (axes[1], "cer", "CER (%)")]:
    for (name, ds, sex), c, mk in zip(SPK, COLORS, MARKERS):
        ax.plot(x, [val(ds, m, k) for m in MODS], color=c, lw=1.0, marker=mk, ms=4, mfc="white", mew=1.0, alpha=0.9, label=f"{name}（{sex}）")
        ax.plot([xg], [val(ds, "real-recording", k)], color=c, marker=mk, ms=4, mfc=c, ls="none")
    ax.plot(x, [pooled(m, k) for m in MODS], color="black", lw=1.8, marker="D", ms=4.5, label="3 人合并")
    ax.plot([xg], [pooled("real-recording", k)], color="black", marker="D", ms=4.5, ls="none")
    ax.axvline(3.8, color="0.6", ls=":", lw=0.9)
    ax.set_xticks(list(x) + [xg]); ax.set_xticklabels(["零样本", "1 min", "5 min", "30 min", "真人录音"])
    ax.set_xlim(-0.4, 5.0); ax.set_ylabel(ylab); ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color="0.9", lw=0.6); ax.set_axisbelow(True)
axes[1].set_ylim(0, 4.5)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, fontsize=9.5, handlelength=2.0, columnspacing=1.2, bbox_to_anchor=(0.5, 1.06))
for ax, t in zip(axes, ["(a) 说话人相似度（越高越好）", "(b) 字错误率（越低越好）"]):
    ax.text(0.5, -0.2, t, transform=ax.transAxes, ha="center", va="top")
fig.tight_layout(w_pad=2.2)
out = os.path.join(RES, "figures"); os.makedirs(out, exist_ok=True)
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(out, f"fig1_data_amount.{ext}"), bbox_inches="tight")
print("->", os.path.normpath(out))
