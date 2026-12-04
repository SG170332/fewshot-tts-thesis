"""读取 Colab 实验产出的评测清单，整理为逐句记录。

一次实验的 eval 目录下，每个 (系统, 测试集) 对应：
  MODEL_<系统>_DATASET_<测试集>.jsonl                 合成清单：id、text、audio_filepath、duration、time
  MODEL_<系统>_DATASET_<测试集>_wavlm_seed_tts.jsonl  排行榜口径：Qwen3-ASR 转写 pred_text、WavLM SIM
  UTMOS_MODEL_<系统>_DATASET_<测试集>.json            UTMOS
  paraformer_metrics.json                            Paraformer 逐句 CER（目录内全部清单）
任务书口径另存于 taskbook_metrics*.json：Whisper large-v3 转写、ECAPA SECS。

逐句记录的字段：
  n / e_q   Qwen3-ASR 口径的参考字数与编辑距离
  e_p       Paraformer 编辑距离，由逐句 CER × n 还原
  n_w / e_w Whisper 口径（繁转简、阿拉伯数字转汉字后再归一化）
  sim / secs / utmos / dur / time
文本归一化使用 open-tts-leaderboard（commit 2cc0ea1）的 cjk_normalizer，其路径由参数或环境变量 OPEN_TTS_LEADERBOARD 给出。
"""
import glob, json, os, re, sys

import kaldialign


def cjk_normalizer(leaderboard=None):
    leaderboard = leaderboard or os.environ.get("OPEN_TTS_LEADERBOARD", "open-tts-leaderboard")
    if leaderboard not in sys.path:
        sys.path.insert(0, leaderboard)
    from normalizer.eval_utils import cjk_normalizer as f
    return f


def load_eval_dir(dirpath, leaderboard=None):
    """返回 {(测试集, 系统): {"utts": [逐句记录], "utmos": [...] 或 None}}。"""
    cjk = cjk_normalizer(leaderboard)
    norm = lambda s: list(cjk(s, language="zh").replace(" ", ""))
    out = {}
    pf = os.path.join(dirpath, "paraformer_metrics.json")
    par = json.load(open(pf, encoding="utf-8")) if os.path.exists(pf) else {}
    for m in sorted(glob.glob(f"{dirpath}/MODEL_*_wavlm_seed_tts.jsonl")):
        base = os.path.basename(m).replace("_wavlm_seed_tts.jsonl", ".jsonl")
        mod, ds = re.match(r"MODEL_(.+)_DATASET_(.+)\.jsonl", base).groups()
        rows = {json.loads(l)["id"]: json.loads(l) for l in open(m, encoding="utf-8") if l.strip()}
        ut = f"{dirpath}/UTMOS_MODEL_{mod}_DATASET_{ds}.json"
        utm = json.load(open(ut, encoding="utf-8")) if os.path.exists(ut) else None
        pr = {r["id"]: r for r in par.get(base, {}).get("rows", [])}
        U = []
        for i, r in rows.items():
            ref = norm(r["text"]); hyp = norm(r.get("pred_text", ""))
            n = len(ref); e_q = kaldialign.edit_distance(ref, hyp)["total"]
            e_p = round(pr[i]["cer"] * n) if i in pr else None
            U.append({"id": i, "n": n, "e_q": e_q, "e_p": e_p, "sim": r.get("sim"), "dur": r.get("duration"), "time": r.get("time")})
        scores = None
        if utm:
            sc = utm.get("scores"); scores = list(sc.values()) if isinstance(sc, dict) else sc
        out[(ds, mod)] = {"utts": U, "utmos": scores}
    return out


def attach_taskbook(ALL, eval_dirs, taskbook_files, leaderboard=None):
    """把任务书口径（Whisper CER、ECAPA SECS）和 UTMOS 并入 ALL 的逐句记录。"""
    import cn2an, opencc
    cjk = cjk_normalizer(leaderboard)
    cc = opencc.OpenCC("t2s")

    def wnorm(t):
        t = cc.convert(t)
        try:
            t = cn2an.transform(t, "an2cn")
        except Exception:
            pass
        return list(cjk(t, language="zh").replace(" ", ""))

    TB = {}
    for p in taskbook_files:
        d = json.load(open(p, encoding="utf-8"))
        TB.update({k: v for k, v in d.items() if k.startswith("MODEL")})
    TEXT = {}
    for dpath in eval_dirs:
        for m in glob.glob(f"{dpath}/MODEL_*.jsonl"):
            if m.endswith("_wavlm_seed_tts.jsonl"):
                continue
            for l in open(m, encoding="utf-8"):
                if l.strip():
                    r = json.loads(l); TEXT[(os.path.basename(m), r["id"])] = r["text"]
    for (ds, mod), v in ALL.items():
        key = f"MODEL_{mod}_DATASET_{ds}.jsonl"; rows = {r["id"]: r for r in TB[key]["rows"]}
        for u in v["utts"]:
            r = rows[u["id"]]; ref = wnorm(TEXT[(key, u["id"])]); hyp = wnorm(r["whisper_large_v3"])
            u["n_w"] = len(ref); u["e_w"] = kaldialign.edit_distance(ref, hyp)["total"]; u["secs"] = r["secs_prompt"]
        if v["utmos"]:
            for u, s in zip(v["utts"], v["utmos"]):
                u["utmos"] = s
    return ALL


def load(eval_dirs, taskbook_files=(), leaderboard=None):
    """读多个 eval 目录并合并；给出 taskbook_files 时一并并入任务书口径。"""
    ALL = {}
    for d in eval_dirs:
        ALL.update(load_eval_dir(d, leaderboard))
    if taskbook_files:
        attach_taskbook(ALL, eval_dirs, taskbook_files, leaderboard)
    return ALL
