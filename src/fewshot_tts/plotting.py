"""论文与周报插图的统一样式：衬线字体、刻度朝内、无图例边框、300 dpi、PDF 内嵌字体。

字体：Liberation Serif（西文）+ Noto Serif CJK SC（中文）。Ubuntu：apt install fonts-liberation fonts-noto-cjk
配色为色盲友好的 Okabe-Ito 色板，前三色依次分配给 SSB0005、SSB0609、SSB0149；合并结果用黑色。
"""
import matplotlib

matplotlib.use("Agg")

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
MARKERS = ["o", "s", "^", "v", "P", "X"]
STYLE = {"font.family": ["Liberation Serif", "Noto Serif CJK SC"], "font.size": 10.5,
         "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "ytick.right": True,
         "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42}


def use_paper_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update(STYLE)
    return plt
