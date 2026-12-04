"""句子级 bootstrap：均值与字错误率的 95% 置信区间，以及同句配对差值。

所有随机数取自同一个 numpy Generator（默认 seed 1234），按调用顺序依次消耗；
同一脚本内调换调用顺序会改变置信区间的末位，结果文件由固定的调用顺序生成。
记录字段约定见 fewshot_tts.results：CER 类指标用 e_<k> / n（k 为 p、q）或 e_w / n_w，其余为逐句数值。
"""
import numpy as np

CER_KEYS = ("p", "q", "w")


def _len_key(k):
    return "n_w" if k == "w" else "n"


class Bootstrap:
    def __init__(self, seed=1234, n_boot=4000):
        self.rng = np.random.default_rng(seed)
        self.B = n_boot

    def ci(self, U, k):
        """返回 (点估计, [2.5%, 97.5%])。CER 为 micro 平均的百分数，其余为句均值。"""
        idx = self.rng.integers(0, len(U), (self.B, len(U)))
        if k in CER_KEYS:
            e = np.array([u["e_" + k] for u in U], float); n = np.array([u[_len_key(k)] for u in U], float)
            return e.sum() / n.sum() * 100, np.percentile(e[idx].sum(1) / n[idx].sum(1) * 100, [2.5, 97.5])
        x = np.array([u[k] for u in U], float)
        return x.mean(), np.percentile(x[idx].mean(1), [2.5, 97.5])

    def paired(self, pairs, mean_keys=("sim", "secs"), cer_keys=("p", "w")):
        """pairs 为 [(系统句, 基线句)]，同一句、同一参考音频。
        返回 {k: (差值, [下限, 上限])}；CER 差值以基线句字数为分母，键名为 cer_<k>。"""
        idx = self.rng.integers(0, len(pairs), (self.B, len(pairs))); r = {}
        for k in mean_keys:
            d = np.array([a[k] - b[k] for a, b in pairs])
            r[k] = (round(float(d.mean()), 4), np.round(np.percentile(d[idx].mean(1), [2.5, 97.5]), 4).tolist())
        for k in cer_keys:
            ea = np.array([a["e_" + k] for a, b in pairs], float); eb = np.array([b["e_" + k] for a, b in pairs], float)
            n = np.array([a[_len_key(k)] for a, b in pairs], float); dd = ea - eb
            r["cer_" + k] = (round(float(dd.sum() / n.sum() * 100), 2),
                             np.round(np.percentile(dd[idx].sum(1) / n[idx].sum(1) * 100, [2.5, 97.5]), 2).tolist())
        return r


def micro_cer(U, k="p"):
    """不做 bootstrap 的字错误率（百分数）。"""
    return sum(u["e_" + k] for u in U) / sum(u[_len_key(k)] for u in U) * 100
