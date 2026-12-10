"""读取第四周起的 GPU 评测目录（eval/），整理为逐句记录。

一次运行的 eval 目录下：
  MODEL_<系统>_DATASET_<说话人>-<test30|test50|hard30>-<r0~r3>.jsonl   合成清单（real-recording 为真人录音）
  paraformer_metrics.json   Paraformer 逐句转写
  speaker_embeddings.npz    全部音频的 WavLM、ERes2NetV2、ECAPA 嵌入（已归一化）
  taskbook_metrics.json     可选：Whisper large-v3 逐句转写与错误数（任务书口径）

逐句记录的字段：
  spk / set / ref / id / text
  n, e_p          Paraformer 口径的字数与编辑距离（与 GPU 端 paraformer_eval 相同的去标点规则）
  n_w, e_w        Whisper 口径（有 taskbook_metrics.json 时）
  <模型>_prompt   与本次所用参考音频的余弦相似度，<模型> 为 wavlm、eres2netv2、ecapa
  <模型>_cent     与该说话人测试集真人录音平均嵌入（留一：去掉同一句）的相似度
  <模型>_gt       与同一句真人录音的相似度（仅测试集）
"""
import glob, json, os, re
from collections import defaultdict

import numpy as np

EMB_MODELS = ("wavlm", "eres2netv2", "ecapa")
_CLEAN = re.compile(r"[\s，。！？、；：“”\"'（）()《》.,!?…—·-]")


def clean(s):
    return _CLEAN.sub("", s)


def lev(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1]); prev = cur
    return dp[len(b)]


def parse_name(path):
    mod, ds = re.match(r"MODEL_(.+)_DATASET_(.+)\.jsonl", os.path.basename(path)).groups()
    spk, sset, ref = ds.split("-")
    return mod, ds, spk.upper(), ("hard" if sset.startswith("hard") else "test"), ref


def load(eval_dir, taskbook=None, with_real=False):
    """返回 {(系统, 说话人, 测试集, 参考): [逐句记录]}。taskbook 默认取 eval_dir/taskbook_metrics.json（若存在）。"""
    par = json.load(open(os.path.join(eval_dir, "paraformer_metrics.json"), encoding="utf-8"))
    tb_path = taskbook or os.path.join(eval_dir, "taskbook_metrics.json")
    tb = json.load(open(tb_path, encoding="utf-8")) if os.path.exists(tb_path) else {}
    z = np.load(os.path.join(eval_dir, "speaker_embeddings.npz"))
    idx = {p: i for i, p in enumerate(z["paths"])}
    E = {m: z[m] for m in EMB_MODELS if m in z.files}
    gt = defaultdict(dict)   # spk -> {id: 行号}
    for p, i in idx.items():
        if p.startswith("gt_"):
            gt[p.split("/")[0][3:].upper()][os.path.basename(p)[:-4]] = i
    out = {}
    for m in sorted(glob.glob(os.path.join(eval_dir, "MODEL_*.jsonl"))):
        if m.endswith("_wavlm_seed_tts.jsonl"): continue
        mod, ds, spk, sset, ref = parse_name(m)
        if mod == "real-recording" and not with_real: continue
        base = os.path.basename(m)
        prow = {r["id"]: r for r in par.get(base, {}).get("rows", [])}
        trow = {r["id"]: r for r in tb.get(base, {}).get("rows", [])}
        U = []
        for l in open(m, encoding="utf-8"):
            if not l.strip(): continue
            r = json.loads(l); a = clean(r["text"])
            u = {"spk": spk, "set": sset, "ref": ref, "id": r["id"], "text": r["text"], "n": len(a), "dur": r.get("duration")}
            if r["id"] in prow: u["e_p"] = lev(a, clean(prow[r["id"]]["paraformer"]))
            if r["id"] in trow: u["e_w"], u["n_w"] = trow[r["id"]]["errors"], trow[r["id"]]["n_chars"]
            v = idx[r["audio_filepath"]]; pr = idx[r["prompt_audio_filepath"]]
            for mk, X in E.items():
                u[f"{mk}_prompt"] = float(X[v] @ X[pr])
                others = [i for k, i in gt[spk].items() if k != r["id"]]
                c = X[others].mean(0); c /= np.linalg.norm(c); u[f"{mk}_cent"] = float(X[v] @ c)
                if r.get("gt_audio_filepath"): u[f"{mk}_gt"] = float(X[v] @ X[idx[r["gt_audio_filepath"]]])
            U.append(u)
        out[(mod, spk, sset, ref)] = U
    return out


def pairs(R, sys_a, sys_b, spks=None, sets=("test",), refs=("r1", "r2", "r3")):
    """同说话人、同测试集、同参考、同一句配对：[(sys_a 句, sys_b 句)]。"""
    P = []
    for (mod, spk, sset, ref), U in R.items():
        if mod != sys_a or sset not in sets or ref not in refs or (spks and spk not in spks): continue
        B = {u["id"]: u for u in R.get((sys_b, spk, sset, ref), [])}
        P += [(u, B[u["id"]]) for u in U if u["id"] in B]
    return P


def paired_ci(P, keys, cer_keys=("p",), rng=None, n_boot=4000):
    """配对差值与句子级 bootstrap 95% 置信区间。CER 为 micro 差值（百分点），以系统句字数为分母。"""
    rng = rng or np.random.default_rng(1234)
    idx = rng.integers(0, len(P), (n_boot, len(P))); r = {"n_pairs": len(P)}
    for k in keys:
        d = np.array([a[k] - b[k] for a, b in P])
        r[k] = (round(float(d.mean()), 4), np.round(np.percentile(d[idx].mean(1), [2.5, 97.5]), 4).tolist())
    for k in cer_keys:
        nk = "n_w" if k == "w" else "n"
        if not all(("e_" + k) in a and ("e_" + k) in b for a, b in P): continue
        dd = np.array([a["e_" + k] - b["e_" + k] for a, b in P], float); n = np.array([a[nk] for a, b in P], float)
        r["cer_" + k] = (round(float(dd.sum() / n.sum() * 100), 2),
                         np.round(np.percentile(dd[idx].sum(1) / n[idx].sum(1) * 100, [2.5, 97.5]), 2).tolist())
    return r


def micro(U, k="p"):
    nk = "n_w" if k == "w" else "n"
    return sum(u["e_" + k] for u in U) / sum(u[nk] for u in U) * 100
