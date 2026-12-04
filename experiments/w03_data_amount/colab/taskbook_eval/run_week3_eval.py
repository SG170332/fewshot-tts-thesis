#!/usr/bin/env python3
"""第三周补评测（Colab GPU）：对第二、三轮的全部合成音频补算任务书指标
（Whisper large-v3 CER、ECAPA-TDNN SECS）。不训练、不合成。
上次失败原因：Colab 的 CUDA 13 环境缺 libcublas.so.12，faster-whisper(CTranslate2) 无法在 GPU 上运行。
本次：装 CUDA 12 的 cublas/cudnn 运行库并设 LD_LIBRARY_PATH；启动时先做一次探测，GPU 不行就退回 CPU（慢，但结果相同）。
"""
import glob, json, os, subprocess, sys, time, zipfile
from pathlib import Path
OUT = Path("/content/outputs"); OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "run_week3_eval.log", "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
def sh(cmd, **kw):
    log("$", cmd); p = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    LOG.write(p.stdout[-20000:] + p.stderr[-20000:]); LOG.flush()
    if p.returncode: log("FAILED", p.returncode, p.stderr[-3000:]); raise RuntimeError(cmd)
    return p.stdout

T0 = time.time()
sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")
sh("pip install -q faster-whisper speechbrain kaldialign librosa nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
if not os.path.exists("/content/open-tts-leaderboard"):
    sh("git clone -q https://github.com/huggingface/open-tts-leaderboard.git /content/open-tts-leaderboard && "
       "cd /content/open-tts-leaderboard && git checkout -q 2cc0ea1")
libs = sh("python -c \"import os,nvidia.cublas.lib as a,nvidia.cudnn.lib as b;print(os.path.dirname(a.__file__)+':'+os.path.dirname(b.__file__))\"").strip()
env = dict(os.environ, LD_LIBRARY_PATH=libs + ":" + os.environ.get("LD_LIBRARY_PATH", ""))

dirs = {}
for tag in ["b", "c"]:
    z = f"/content/results_week3{tag}.zip"
    if not os.path.exists(z): log("未上传", z); continue
    d = Path(f"/content/r{tag}"); d.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as zf: zf.extractall(d)
    dirs[tag] = d / "eval"; log(tag, len(glob.glob(str(dirs[tag] / "MODEL_*.jsonl"))), "manifests")

EVAL_CODE = r'''
import glob, json, os, sys, time
import numpy as np, torch, librosa, kaldialign
sys.path.insert(0, "/content/open-tts-leaderboard")
from normalizer.eval_utils import cjk_normalizer
EVAL, OUTF = sys.argv[1], sys.argv[2]
backend = None
try:
    from faster_whisper import WhisperModel
    asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
    list(asr.transcribe(np.zeros(16000, np.float32), language="zh")[0])   # 探测：真正跑一次编码
    backend = "faster-whisper large-v3 cuda fp16"
except Exception as e:
    print("GPU 不可用，改用 CPU int8:", repr(e)[:300], flush=True)
    from faster_whisper import WhisperModel
    asr = WhisperModel("large-v3", device="cpu", compute_type="int8"); backend = "faster-whisper large-v3 cpu int8"
print("ASR backend:", backend, flush=True)
from speechbrain.inference.speaker import EncoderClassifier
dev = "cuda" if torch.cuda.is_available() else "cpu"
ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/content/sb_ecapa", run_opts={"device": dev})
cache = {}
def emb(p):
    if p not in cache:
        w, _ = librosa.load(p, sr=16000)
        e = ecapa.encode_batch(torch.tensor(w)[None].to(dev)).squeeze().detach().cpu().numpy(); cache[p] = e / np.linalg.norm(e)
    return cache[p]
def norm(s): return list(cjk_normalizer(s, language="zh").replace(" ", ""))
out = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
out["_backend"] = backend
mans = sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl"))
for m in mans:
    key = os.path.basename(m)
    if key in out: continue
    rows = [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()]; res = []; t0 = time.time()
    for r in rows:
        a = os.path.join(EVAL, r["audio_filepath"])
        segs, _ = asr.transcribe(librosa.load(a, sr=16000)[0].astype(np.float32), language="zh", beam_size=5, vad_filter=False)
        hyp = "".join(s.text for s in segs); ref, h = norm(r["text"]), norm(hyp)
        d = {"id": r.get("id"), "whisper_large_v3": hyp, "errors": kaldialign.edit_distance(ref, h)["total"], "n_chars": len(ref),
             "secs_prompt": round(float(emb(a) @ emb(os.path.join(EVAL, r["prompt_audio_filepath"]))), 4)}
        if r.get("gt_audio_filepath"): d["secs_gt"] = round(float(emb(a) @ emb(os.path.join(EVAL, r["gt_audio_filepath"]))), 4)
        res.append(d)
    summ = {"n": len(res), "cer_whisper_raw": round(sum(x["errors"] for x in res) / max(sum(x["n_chars"] for x in res), 1), 4),
            "secs_prompt": round(float(np.mean([x["secs_prompt"] for x in res])), 4)}
    if any("secs_gt" in x for x in res): summ["secs_gt"] = round(float(np.mean([x["secs_gt"] for x in res if "secs_gt" in x])), 4)
    out[key] = {"summary": summ, "rows": res}
    json.dump(out, open(OUTF, "w"), ensure_ascii=False, indent=1)
    print(key, summ, f"{time.time()-t0:.0f}s", flush=True)
print("EVAL DONE")
'''
Path("/content/taskbook_eval.py").write_text(EVAL_CODE, "utf-8")
status = {}
for tag, d in dirs.items():
    outf = OUT / f"taskbook_metrics_week3{tag}.json"; t = time.time()
    p = subprocess.run(["python", "/content/taskbook_eval.py", str(d), str(outf)], env=env, capture_output=True, text=True)
    (OUT / f"taskbook_week3{tag}.log").write_text(p.stdout + "\n--- STDERR ---\n" + p.stderr[-50000:], "utf-8")
    log(p.stdout[-4000:])
    status[tag] = {"ok": p.returncode == 0, "sec": round(time.time() - t, 1)}
    if p.returncode: log("STDERR", p.stderr[-3000:])
status["total_min"] = round((time.time() - T0) / 60, 1)
(OUT / "eval_status.json").write_text(json.dumps(status, indent=1), "utf-8")
log("=== WEEK3 EVAL DONE ===", status)
