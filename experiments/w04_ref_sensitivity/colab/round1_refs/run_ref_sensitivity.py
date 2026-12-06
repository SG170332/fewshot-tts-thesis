#!/usr/bin/env python3
"""第四周：参考音频敏感性分析（Colab GPU 端运行，由 run_ref_colab.sh 调用）。

问题：第三周每个说话人只用 1 条参考音频（ref_clips.txt 第 1 条），零样本和 LoRA 共用；
SIM / SECS 又是拿合成结果与这条参考比。结论（尤其“微调增益受零样本克隆质量限制”与
“微调降低难句稳定性”）可能混入了这条参考的影响。
做法：不训练，复用第三周的 LoRA 权重（8 epoch），每人 3 条预留参考各跑一遍：
  - 测试集（30 / 50 / 50 句）：零样本、LoRA 1/5/30 分钟；并为每条参考写一份真人录音清单
  - 难例集 hard30（可关）：零样本、LoRA 5/30 分钟
  - 参考 r1 与第三周相同，可顺带检验第三周结果能否复现
评测：Paraformer CER；任务书口径 Whisper large-v3 CER 与 ECAPA SECS；
     说话人嵌入：WavLM-Large（seed-tts-eval SIM 模型）与 ECAPA，保存全部音频的嵌入，
     本地据此计算三种相似度：对参考音频、对同句真人录音、对该说话人其他真人录音的平均嵌入（留一）。
固定：GPT-SoVITS commit 6d51ffc，seed=1234，fp16；合成参数与第三周相同。
产物（/content/outputs）：results_refs.zip（清单、指标、嵌入、日志、全部合成音频）
"""
import glob, json, os, re, shutil, subprocess, sys, threading, time, traceback, zipfile
from pathlib import Path

WORK = Path("/content"); REPO = WORK / "GPT-SoVITS"; OUT = WORK / "outputs"; EVAL = OUT / "eval"
OUT.mkdir(parents=True, exist_ok=True); EVAL.mkdir(parents=True, exist_ok=True)
PY = "/content/mamba/envs/gsv/bin/python"
COMMIT_SHA = "6d51ffc"; LB_COMMIT = "2cc0ea1"; SEED = 1234
SUBSETS = ["1min", "5min", "30min"]
DATA_ROOT = WORK / "data"

# ---------- logging: tee everything into outputs/run_refs.log ----------
class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for f in self.s: f.write(x); f.flush()
    def flush(self):
        for f in self.s: f.flush()
_log = open(OUT / "run_refs.log", "a", encoding="utf-8")
sys.stdout = Tee(sys.__stdout__, _log); sys.stderr = Tee(sys.__stderr__, _log)

STATUS = {}
def save_status(): (OUT / "stage_status.json").write_text(json.dumps(STATUS, indent=2, ensure_ascii=False), "utf-8")

def stage(name, fn, *a, critical=False, **k):
    t0 = time.time(); print(f"\n########## STAGE {name} ##########", flush=True)
    try:
        r = fn(*a, **k); STATUS[name] = {"ok": True, "sec": round(time.time() - t0, 1)}; save_status(); return r
    except Exception as e:
        STATUS[name] = {"ok": False, "sec": round(time.time() - t0, 1), "error": f"{type(e).__name__}: {e}"[:2000]}
        save_status(); traceback.print_exc()
        if critical: raise
        return None

def sh(cmd, env=None):
    print(f"\n$ {cmd[:300]}", flush=True)
    p = subprocess.run(cmd, shell=True, env=env, executable="/bin/bash")
    if p.returncode != 0: raise RuntimeError(f"command failed ({p.returncode}): {cmd[:200]}")

def gsv_env(extra=None):
    env = os.environ.copy()
    env["PATH"] = "/content/mamba/envs/gsv/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = f"{REPO}:{REPO / 'GPT_SoVITS'}:" + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"; env["version"] = "v4"
    if extra: env.update({k: str(v) for k, v in extra.items()})
    return env

def run_monitored(name, cmd, extra_env=None):
    env = gsv_env(extra_env); peak = [0]; stop = [False]
    def poll():
        while not stop[0]:
            try:
                o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
                peak[0] = max(peak[0], max(int(x) for x in o.split()))
            except Exception: pass
            time.sleep(1)
    th = threading.Thread(target=poll, daemon=True); th.start(); t0 = time.time()
    print(f"\n===== [{name}] START =====", flush=True)
    p = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True)
    el = round(time.time() - t0, 2); stop[0] = True; th.join(timeout=2)
    print(f"===== [{name}] EXIT={p.returncode} | TIME={el}s | PEAK_VRAM={peak[0]} MiB =====", flush=True)
    (OUT / "train_logs").mkdir(exist_ok=True)
    (OUT / "train_logs" / f"{name}.log").write_text(p.stdout[-200000:] + "\n--- STDERR ---\n" + p.stderr[-200000:], "utf-8")
    if p.returncode != 0:
        print(p.stdout[-3000:], "\n--- STDERR ---\n", p.stderr[-3000:], flush=True)
        raise RuntimeError(f"{name} failed ({p.returncode})")
    return {"elapsed_sec": el, "peak_vram_mib": peak[0]}

# ====================================================================== 0. GPU
def s0_gpu():
    info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
    (OUT / "gpu_info.txt").write_text(info + "\n"); print("GPU:", info); return info

# ====================================================================== 1. env（沿用第二周脚本 + v4 权重）
def s1_env():
    sh(rf"""
set -e
cd /content
if [ ! -f /content/micromamba ]; then curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba --strip-components=1; fi
export MAMBA_ROOT_PREFIX=/content/mamba
if [ ! -d /content/mamba/envs/gsv ]; then /content/micromamba create -y -n gsv -c conda-forge python=3.10 ffmpeg cmake make unzip; fi
if [ ! -d /content/GPT-SoVITS ]; then git clone https://github.com/RVC-Boss/GPT-SoVITS.git /content/GPT-SoVITS && cd /content/GPT-SoVITS && git checkout {COMMIT_SHA}; fi
cd /content/GPT-SoVITS
PY=/content/mamba/envs/gsv/bin/python; PIP=/content/mamba/envs/gsv/bin/pip
if ! $PY -c 'import torch, torchaudio, librosa, pytorch_lightning, resampy, funasr, peft' 2>/dev/null; then
  $PIP install -q torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu126
  $PIP install -q -r extra-req.txt --no-deps
  $PIP install -q -r requirements.txt
  $PIP install -q --force-reinstall --no-deps torchaudio --index-url https://download.pytorch.org/whl/cu126
  $PIP install -q resampy peft
fi
if [ ! -d GPT_SoVITS/pretrained_models/gsv-v2final-pretrained ]; then
  curl -fL --retry 5 https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip -o pretrained_models.zip
  unzip -q -o pretrained_models.zip -d GPT_SoVITS && rm -f pretrained_models.zip
fi
# v4 所需权重（若整包里缺失则单独下载）
HF=https://huggingface.co/lj1995/GPT-SoVITS/resolve/main
mkdir -p GPT_SoVITS/pretrained_models/gsv-v4-pretrained
[ -s GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth ] || curl -fL --retry 5 $HF/gsv-v4-pretrained/s2Gv4.pth -o GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth
[ -s GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth ] || curl -fL --retry 5 $HF/gsv-v4-pretrained/vocoder.pth -o GPT_SoVITS/pretrained_models/gsv-v4-pretrained/vocoder.pth
[ -s GPT_SoVITS/pretrained_models/s1v3.ckpt ] || curl -fL --retry 5 $HF/s1v3.ckpt -o GPT_SoVITS/pretrained_models/s1v3.ckpt
if [ ! -d GPT_SoVITS/text/G2PWModel ]; then
  curl -fL --retry 5 https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/G2PWModel.zip -o G2PWModel.zip
  unzip -q -o G2PWModel.zip -d GPT_SoVITS/text && rm -f G2PWModel.zip
fi
if [ ! -d /content/mamba/envs/gsv/nltk_data ]; then
  curl -fL --retry 5 https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/nltk_data.zip -o nltk_data.zip
  unzip -q -o nltk_data.zip -d /content/mamba/envs/gsv && rm -f nltk_data.zip
fi
PYOPENJTALK_PREFIX=$($PY -c 'import os, pyopenjtalk; print(os.path.dirname(pyopenjtalk.__file__))')
if [ ! -d "$PYOPENJTALK_PREFIX/open_jtalk_dic_utf_8-1.11" ]; then
  curl -fL --retry 5 https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/open_jtalk_dic_utf_8-1.11.tar.gz -o open_jtalk_dic.tar.gz
  tar -xzf open_jtalk_dic.tar.gz -C "$PYOPENJTALK_PREFIX" && rm -f open_jtalk_dic.tar.gz
fi
ls -la GPT_SoVITS/pretrained_models GPT_SoVITS/pretrained_models/gsv-v4-pretrained
$PY -c 'import torch, peft; print("GSV ENV READY", torch.__version__, peft.__version__, torch.cuda.get_device_name(0))'
""")

# ====================================================================== 配置
CFG = {"hard": True, "infer_parallel": 4}
if os.path.exists("/content/ref_config.json"):
    CFG.update(json.load(open("/content/ref_config.json")))
SPEAKERS = ["SSB0005", "SSB0609", "SSB0149"]
SUBSETS = ["1min", "5min", "30min"]
HARD_SUBSETS = ["5min", "30min"]
N_REFS = 3
EP_MAX = 8            # 第三周正式结果用 8 epoch
TRAIN = {}            # infer_pool 记录预热显存
S2G_V4 = "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"
S1_V3 = "GPT_SoVITS/pretrained_models/s1v3.ckpt"

def D(spk): return DATA_ROOT / spk.lower()

# ====================================================================== 2. data
def s2_data():
    for spk in SPEAKERS:
        z = f"/content/aishell3_{spk}_subsets.zip"
        if not os.path.exists(z): raise FileNotFoundError(z)
        d = D(spk); d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf: zf.extractall(d)
        lines = []
        for l in (d / "test.list").read_text("utf-8").splitlines():
            if not l.strip(): continue
            p = l.split("|"); p[0] = str(d / p[0]); assert os.path.exists(p[0]), p[0]; lines.append("|".join(p))
        (d / "test_abs.list").write_text("\n".join(lines) + "\n", "utf-8")
        refs = [l for l in (d / "ref_clips.txt").read_text("utf-8").splitlines() if l.strip()]
        assert len(refs) >= N_REFS, (spk, refs)
        print(spk, "test", len(lines), "refs", [r.split("|")[0] for r in refs[:N_REFS]])
    if CFG["hard"] and not os.path.exists("/content/hard30.txt"): raise FileNotFoundError("/content/hard30.txt")

# ====================================================================== 3. weights（第三周产物）
def s3_weights():
    for z in ["/content/weights_week3b.zip", "/content/weights_week3c.zip"]:
        if not os.path.exists(z): raise FileNotFoundError(z)
        with zipfile.ZipFile(z) as zf: zf.extractall(REPO)
    found = {}
    for spk in SPEAKERS:
        for k in SUBSETS:
            s1, s2 = weights_of(spk, k, EP_MAX)
            if not (s1 and s2): raise FileNotFoundError(f"{spk} {k} ep{EP_MAX}: s1={s1} s2={s2}")
            found[f"{spk}_{k}"] = [os.path.basename(s1), os.path.basename(s2)]
    (OUT / "weights_used.json").write_text(json.dumps(found, indent=1), "utf-8"); print(json.dumps(found, indent=1))

# ====================================================================== 4. items：每人 3 条参考
def refs_of(spk):
    out = []
    for j, l in enumerate([l for l in (D(spk) / "ref_clips.txt").read_text("utf-8").splitlines() if l.strip()][:N_REFS], 1):
        fn, txt = l.split("|", 1)
        pdir = EVAL / "prompts"; pdir.mkdir(exist_ok=True); shutil.copy2(D(spk) / "ref_clips" / fn, pdir / fn)
        out.append({"ref": f"r{j}", "prompt_abs": str(pdir / fn), "prompt_rel": f"prompts/{fn}", "prompt_text": txt})
    return out

def test_items(spk, ref):
    import soundfile as sf
    g = EVAL / f"gt_{spk.lower()}"; g.mkdir(exist_ok=True); items = []
    for l in (D(spk) / "test_abs.list").read_text("utf-8").splitlines():
        if not l.strip(): continue
        p = l.split("|"); fid = os.path.basename(p[0])[:-4]
        if not (g / f"{fid}.wav").exists(): shutil.copy2(p[0], g / f"{fid}.wav")
        r = {k: v for k, v in ref.items() if k != "ref"}
        items.append({"id": fid, "text": p[3], **r, "gt_rel": f"{g.name}/{fid}.wav"})
    name = f"{spk.lower()}-test{len(items)}-{ref['ref']}"
    with open(EVAL / f"MODEL_real-recording_DATASET_{name}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"audio_filepath": it["gt_rel"], "duration": round(sf.info(EVAL / it["gt_rel"]).duration, 3), "time": 0.0,
                                "text": it["text"], "pred_text": "", "prompt_audio_filepath": it["prompt_rel"], "id": it["id"],
                                "gt_audio_filepath": it["gt_rel"]}, ensure_ascii=False) + "\n")
    return {"name": name, "items": items}

def hard_items(spk, ref):
    r = {k: v for k, v in ref.items() if k != "ref"}; items = []
    for l in Path("/content/hard30.txt").read_text("utf-8").splitlines():
        if l.strip(): fid, txt = l.split("|", 1); items.append({"id": fid, "text": txt, **r})
    return {"name": f"{spk.lower()}-hard30-{ref['ref']}", "items": items}

# ====================================================================== 5. 合成（与第三周相同的单句合成与并行调度）
INFER_CODE = r'''
import glob, json, os, re, sys, time, traceback
import soundfile as sf
sys.path.insert(0, "/content/GPT-SoVITS"); sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS"); os.chdir("/content/GPT-SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
# 并行安全：官方 TTS_Config 每次加载权重都会改写共享的 configs/tts_infer.yaml，多进程同时读写会读到半个文件。
# 这里改为直接传入配置字典，并禁止写回；权重、精度、设备与串行时完全相同。
TTS_Config.save_configs = lambda self, configs_path=None: None
job = json.load(open(sys.argv[1]))
EVAL = job["eval_dir"]
c = dict(TTS_Config.default_configs["v4"]); c.update({"device": "cuda", "is_half": True, "version": "v4",
                                                      "t2s_weights_path": job["s1"], "vits_weights_path": job["s2"]})
cfg = TTS_Config({"custom": c})
tts = TTS(cfg)
print("MODEL LOADED", flush=True)
def is_oom(e):
    m = str(e).lower(); return "out of memory" in m or "cublas_status_alloc_failed" in m or "outofmemory" in type(e).__name__.lower()
for ds in job["datasets"]:
    man = os.path.join(EVAL, f"MODEL_{job['model']}_DATASET_{ds['name']}.jsonl")
    wdir = os.path.join(EVAL, f"{job['model']}__{ds['name']}"); os.makedirs(wdir, exist_ok=True)
    with open(man, "w", encoding="utf-8") as f:
        for i, it in enumerate(ds["items"]):
            rel = f"{job['model']}__{ds['name']}/{it['id']}.wav"
            try:
                t0 = time.time()
                chunks = list(tts.run({"text": it["text"], "text_lang": "zh", "ref_audio_path": it["prompt_abs"],
                    "prompt_text": it["prompt_text"], "prompt_lang": "zh", "seed": 1234, "top_k": 15, "top_p": 1.0,
                    "temperature": 1.0, "text_split_method": "cut5", "batch_size": 1, "sample_steps": 32,
                    "super_sampling": False, "return_fragment": False}))
                sr, audio = chunks[-1]
                el = time.time() - t0
                sf.write(os.path.join(EVAL, rel), audio, sr)
                dur = len(audio) / sr
            except Exception as e:
                traceback.print_exc()
                if is_oom(e):
                    print("OOM_ABORT", it["id"], flush=True); sys.exit(3)
                print("FAILED", it["id"], e, flush=True); continue
            f.write(json.dumps({"audio_filepath": rel, "duration": round(dur, 3), "time": round(el, 3), "text": it["text"],
                                "pred_text": "", "prompt_audio_filepath": it["prompt_rel"], "id": it["id"],
                                **({"gt_audio_filepath": it["gt_rel"]} if it.get("gt_rel") else {})}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0: print(job["model"], ds["name"], i, round(el, 2), "s", round(dur, 2), "s audio", flush=True)
print("INFER DONE", job["model"])
'''

def run_infer(model, s1, s2, datasets, eval_dir=None):
    job = {"model": model, "s1": s1, "s2": s2, "eval_dir": str(eval_dir or EVAL), "datasets": datasets}
    tag = f"{model}__{datasets[0]['name']}"
    jp = OUT / "jobs" / f"job_{tag}.json"; jp.parent.mkdir(exist_ok=True); jp.write_text(json.dumps(job, ensure_ascii=False), "utf-8")
    (WORK / "infer.py").write_text(INFER_CODE, "utf-8")
    m = run_monitored(f"INFER-{tag}", [PY, str(WORK / "infer.py"), str(jp)], {"version": "v2" if "v2" in model else "v4"})
    TRAIN["_warmup_peak_mib"] = m.get("peak_vram_mib", 0); return m

# ---------------------------------------------------------------------- 并行合成调度
# 每句的合成方式与串行完全相同，只是同时跑几个进程把 A100 用满。
#  - 先串行跑 1 个任务预热（建好 jieba/G2PW/语言检测等缓存）并测出单进程显存峰值
#  - 准入控制：已承诺显存 + 新任务 <= 总显存 - 2 GB；实际空闲显存够；可用内存 >= 6 GB；
#    上一个启动的任务打印 MODEL LOADED（或已过 120 s）后才启动下一个，避免同时加载时显存估计失准
#  - 失败处理：显存不足（OOM）或其他错误整体重试，最多 3 次；OOM 后并发上限减 1
#  - 并行时每句耗时会被拉长，所以 RTF 另做一次串行测量（见 rtf_serial）
PAR_MAX = int(CFG.get("infer_parallel", 4))
RAM_PER_JOB_MIB, SAFETY_MIB, LOAD_WAIT, JOB_TIMEOUT, MAX_TRIES = 6000, 2048, 120, 2400, 3

def gpu_mem_mib():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"], text=True)
    f, t = (int(x) for x in o.strip().splitlines()[0].split(",")); return f, t

def ram_avail_mib():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) // 1024
    return 10 ** 9

def _job_tag(j): return f"{j['model']}__{j['datasets'][0]['name']}"

def _manifest_rows(j):
    n = 0
    for ds in j["datasets"]:
        m = EVAL / f"MODEL_{j['model']}_DATASET_{ds['name']}.jsonl"
        if m.exists(): n += sum(1 for l in m.read_text("utf-8").splitlines() if l.strip())
    return n

def infer_pool(jobs):
    """jobs: [{'stage','model','s1','s2','datasets'}]。返回每个任务的记录，写入 STATUS 与 outputs/infer_schedule.json。"""
    if not jobs: return {}
    (WORK / "infer.py").write_text(INFER_CODE, "utf-8")
    (OUT / "jobs").mkdir(exist_ok=True); (OUT / "train_logs").mkdir(exist_ok=True)
    rec = {}
    # 1) 预热：第一个任务串行跑，测单进程显存峰值
    first, queue = jobs[0], list(jobs[1:])
    t0 = time.time()
    try:
        m = run_infer(first["model"], first["s1"], first["s2"], first["datasets"])
        ok = True
    except Exception as e:
        m, ok = {}, False; print("warm-up failed, 后续改为串行:", e, flush=True)
    per_job = max(int(TRAIN.get("_warmup_peak_mib", 0) or 0), 3000)
    rec[first["stage"]] = {"ok": ok, "sec": round(time.time() - t0, 1), "parallel": 1, "tries": 1,
                           "rows": _manifest_rows(first), "items": sum(len(d["items"]) for d in first["datasets"])}
    STATUS[first["stage"]] = rec[first["stage"]]; save_status()
    if not ok: queue.insert(0, first)
    _, total = gpu_mem_mib()
    per_job = int(max(per_job, 3000) * 1.15)
    cap = 1 if not ok else max(1, min(PAR_MAX, (total - SAFETY_MIB) // per_job))
    print(f"[pool] per_job≈{per_job} MiB, total={total} MiB, cap={cap}, queue={len(queue)}", flush=True)
    running = {}   # pid -> (proc, job, t_start, logf, logpath)
    last_launch = None
    tries = {j["stage"]: (1 if j is first else 0) for j in jobs}
    while queue or running:
        # 回收
        for pid, (pr, j, ts, lf, lp) in list(running.items()):
            rc = pr.poll()
            if rc is None and time.time() - ts > JOB_TIMEOUT:
                pr.kill(); pr.wait(); rc = -9; print(f"[pool] timeout {j['stage']}", flush=True)
            if rc is None: continue
            lf.close(); del running[pid]
            log = Path(lp).read_text("utf-8", errors="ignore")
            items = sum(len(d["items"]) for d in j["datasets"]); rows = _manifest_rows(j)
            oom = rc == 3 or "out of memory" in log.lower()
            if rc == 0:
                rec[j["stage"]] = {"ok": True, "sec": round(time.time() - ts, 1), "parallel": len(running) + 1,
                                   "tries": tries[j["stage"]], "rows": rows, "items": items,
                                   **({"warning": f"{items - rows} 句合成失败"} if rows < items else {})}
                print(f"[pool] done {j['stage']} {rows}/{items} in {rec[j['stage']]['sec']}s", flush=True)
            elif tries[j["stage"]] < MAX_TRIES:
                if oom: cap = max(1, cap - 1)
                print(f"[pool] retry {j['stage']} (rc={rc}, oom={oom}) → cap={cap}", flush=True)
                queue.append(j)
            else:
                rec[j["stage"]] = {"ok": False, "error": f"rc={rc} oom={oom}，见 train_logs/INFER-{_job_tag(j)}.log", "tries": tries[j["stage"]]}
                print(f"[pool] FAILED {j['stage']}", flush=True)
            if j["stage"] in rec: STATUS[j["stage"]] = rec[j["stage"]]; save_status()
        # 准入
        while queue and len(running) < cap:
            if last_launch is not None:
                lp_last, t_last = last_launch
                loaded = "MODEL LOADED" in Path(lp_last).read_text("utf-8", errors="ignore")
                if not loaded and time.time() - t_last < LOAD_WAIT: break
            free, total = gpu_mem_mib()
            if per_job * (len(running) + 1) > total - SAFETY_MIB or free < per_job * 0.8 or ram_avail_mib() < RAM_PER_JOB_MIB:
                break
            j = queue.pop(0); tries[j["stage"]] += 1
            tag = _job_tag(j); jp = OUT / "jobs" / f"job_{tag}.json"
            jp.write_text(json.dumps({"model": j["model"], "s1": j["s1"], "s2": j["s2"], "eval_dir": str(EVAL), "datasets": j["datasets"]}, ensure_ascii=False), "utf-8")
            lp = OUT / "train_logs" / f"INFER-{tag}.log"; lf = open(lp, "w", encoding="utf-8")
            pr = subprocess.Popen([PY, str(WORK / "infer.py"), str(jp)], cwd=str(REPO), env=gsv_env({"version": "v4"}),
                                  stdout=lf, stderr=subprocess.STDOUT)
            running[pr.pid] = (pr, j, time.time(), lf, str(lp)); last_launch = (str(lp), time.time())
            print(f"[pool] start {j['stage']} (try {tries[j['stage']]}), running={len(running)}/{cap}, free={free} MiB", flush=True)
        time.sleep(2)
    (OUT / "infer_schedule.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), "utf-8")
    bad = [k for k, v in rec.items() if not v.get("ok")]
    if bad: print("[pool] 失败任务:", bad, flush=True)
    return rec

def latest(pattern):
    def ep(p):
        m = re.search(r"[-_]e(\d+)", os.path.basename(p)); return int(m.group(1)) if m else -1
    fs = sorted(glob.glob(str(REPO / pattern)), key=ep); return fs[-1] if fs else None

def weights_of(spk, k, ep):
    """取指定 epoch 的权重：新说话人来自本轮（一次训练中途保存），SSB0005 来自第二轮。"""
    if spk == "SSB0005":
        return latest(f"GPT_weights_v4/w3b_ssb0005_{k}-*.ckpt"), latest(f"SoVITS_weights_v4/w3b_ssb0005_{k}_ep{ep}_e{ep}_s*.pth")
    return latest(f"GPT_weights_v4/w3c_{spk.lower()}_{k}-*.ckpt"), latest(f"SoVITS_weights_v4/w3c_{spk.lower()}_{k}_e{ep}_s*.pth")

# ====================================================================== 6. 评测
TASKBOOK_CODE = r"""
import glob, json, os, sys
import numpy as np, torch, librosa, kaldialign
sys.path.insert(0, "/content/open-tts-leaderboard")
from normalizer.eval_utils import cjk_normalizer
from faster_whisper import WhisperModel
from speechbrain.inference.speaker import EncoderClassifier
EVAL = sys.argv[1]
mans = sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl"))
try:
    asr = WhisperModel("large-v3", device="cuda", compute_type="float16")
    list(asr.transcribe(np.zeros(16000, np.float32), language="zh")[0])   # 探测：真正跑一次，确认 GPU 可用
    print("ASR backend: faster-whisper large-v3 cuda fp16", flush=True)
except Exception as e:
    print("faster-whisper GPU 失败，改用 CPU int8（慢，结果相同）:", repr(e)[:300], flush=True)
    asr = WhisperModel("large-v3", device="cpu", compute_type="int8")
dev = "cuda" if torch.cuda.is_available() else "cpu"
ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/content/sb_ecapa", run_opts={"device": dev})
cache = {}
def emb(p):
    if p not in cache:
        w, _ = librosa.load(p, sr=16000)
        e = ecapa.encode_batch(torch.tensor(w)[None].to(dev)).squeeze().detach().cpu().numpy(); cache[p] = e / np.linalg.norm(e)
    return cache[p]
def norm(s): return list(cjk_normalizer(s, language="zh").replace(" ", ""))
out_path = f"{EVAL}/taskbook_metrics.json"
out = json.load(open(out_path)) if os.path.exists(out_path) else {}
for m in mans:
    key = os.path.basename(m)
    if key in out: continue
    rows = [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()]
    res = []
    for r in rows:
        a = os.path.join(EVAL, r["audio_filepath"])
        segs, _ = asr.transcribe(librosa.load(a, sr=16000)[0].astype(np.float32), language="zh", beam_size=5, vad_filter=False)
        hyp = "".join(s.text for s in segs); ref, h = norm(r["text"]), norm(hyp)
        d = {"id": r.get("id"), "whisper_large_v3": hyp, "errors": kaldialign.edit_distance(ref, h)["total"], "n_chars": len(ref),
             "secs_prompt": round(float(emb(a) @ emb(os.path.join(EVAL, r["prompt_audio_filepath"]))), 4),
             "rtf": round(r["time"] / r["duration"], 4) if r.get("time") else None}
        if r.get("gt_audio_filepath"): d["secs_gt"] = round(float(emb(a) @ emb(os.path.join(EVAL, r["gt_audio_filepath"]))), 4)
        res.append(d)
    summ = {"n": len(res), "cer_whisper": round(sum(x["errors"] for x in res) / max(sum(x["n_chars"] for x in res), 1), 4),
            "secs_prompt": round(float(np.mean([x["secs_prompt"] for x in res])), 4)}
    if any("secs_gt" in x for x in res): summ["secs_gt"] = round(float(np.mean([x["secs_gt"] for x in res if "secs_gt" in x])), 4)
    rt = [x["rtf"] for x in res if x["rtf"]]
    if rt: summ["rtf_mean"] = round(float(np.mean(rt)), 4)
    out[key] = {"summary": summ, "rows": res}
    json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=1)
    print(key, summ, flush=True)
print("TASKBOOK DONE")
"""

PARAFORMER_CODE = r'''
import glob, json, os, re, sys
from funasr import AutoModel
EVAL = sys.argv[1]
asr = AutoModel(model="paraformer-zh", disable_update=True)
clean = lambda s: re.sub(r"[\s，。！？、；：“”\"'（）()《》.,!?…—·-]", "", s)
def lev(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1]); prev = cur
    return dp[len(b)]
out = {}
for m in sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl")):
    rows = [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()]
    errs = chars = 0; res = []
    for r in rows:
        hyp = asr.generate(input=os.path.join(EVAL, r["audio_filepath"]))[0]["text"].replace(" ", "")
        a, b = clean(r["text"]), clean(hyp); e = lev(a, b); errs += e; chars += len(a)
        res.append({"id": r.get("id"), "paraformer": hyp, "cer": round(e / max(len(a), 1), 4)})
    out[os.path.basename(m)] = {"cer_paraformer_micro": round(errs / max(chars, 1), 4), "rows": res}
    print(os.path.basename(m), out[os.path.basename(m)]["cer_paraformer_micro"], flush=True)
json.dump(out, open(f"{EVAL}/paraformer_metrics.json", "w"), ensure_ascii=False, indent=1)
'''

def s6c_paraformer():
    (WORK / "paraformer_eval.py").write_text(PARAFORMER_CODE, "utf-8")
    run_monitored("EVAL-paraformer", [PY, str(WORK / "paraformer_eval.py"), str(EVAL)])

def s6_eval_env():
    sh(f"""
set -e
pip install -q "transformers==5.25.1" accelerate speechbrain faster-whisper kaldialign regex soundfile librosa huggingface_hub nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
cd /content && ( [ -d open-tts-leaderboard ] || git clone -q https://github.com/huggingface/open-tts-leaderboard.git ) && cd open-tts-leaderboard && git checkout -q {LB_COMMIT}
python -c "import torch, transformers; print('EVAL ENV', torch.__version__, transformers.__version__, torch.cuda.is_available())"
""")

def cuda12_env():
    """faster-whisper（CTranslate2）需要 CUDA 12 的 cublas/cudnn；Colab 现为 CUDA 13，补装运行库并加入 LD_LIBRARY_PATH。"""
    libs = subprocess.check_output(["python", "-c", "import os,nvidia.cublas.lib as a,nvidia.cudnn.lib as b;"
                                    "print(os.path.dirname(a.__file__)+':'+os.path.dirname(b.__file__))"], text=True).strip()
    return dict(os.environ, LD_LIBRARY_PATH=libs + ":" + os.environ.get("LD_LIBRARY_PATH", ""))

def run_py(name, code, args, env=None):
    path = WORK / f"{name}.py"; path.write_text(code, "utf-8")
    p = subprocess.run(["python", str(path), *args], capture_output=True, text=True, env=env)
    (OUT / "train_logs").mkdir(exist_ok=True)
    (OUT / "train_logs" / f"EVAL-{name}.log").write_text(p.stdout[-200000:] + "\n--- STDERR ---\n" + p.stderr[-200000:], "utf-8")
    print(p.stdout[-3000:], flush=True)
    if p.returncode != 0:
        print("--- STDERR ---\n", p.stderr[-5000:], flush=True); raise RuntimeError(f"{name} failed ({p.returncode})")

def s6b_taskbook():
    run_py("taskbook_eval", TASKBOOK_CODE, [str(EVAL)], env=cuda12_env())

EMB_CODE = r'''
"""对全部清单涉及的音频（合成、参考、真人录音）提取两种说话人嵌入并保存；同时给出各清单的三种平均相似度。"""
import glob, json, os, sys
import numpy as np, torch, librosa
sys.path.insert(0, "/content/open-tts-leaderboard/transformers")
from score_similarity import (WavLMSeedTtsEmbedder, _resolve_wavlm_seed_tts_checkpoint, WAVLM_SEED_TTS_REPO_ID,
                              WAVLM_SEED_TTS_FILENAME, WAVLM_SEED_TTS_SHA256, WAVLM_BACKBONE_CONFIG_ID)
from transformers.audio_utils import load_audio
from speechbrain.inference.speaker import EncoderClassifier
EVAL = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
mans = sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl"))
rows = {os.path.basename(m): [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()] for m in mans}
paths = set()
for rs in rows.values():
    for r in rs:
        for k in ("audio_filepath", "prompt_audio_filepath", "gt_audio_filepath"):
            if r.get(k): paths.add(r[k])
paths |= {os.path.relpath(p, EVAL) for p in glob.glob(f"{EVAL}/gt_*/*.wav")}
paths = sorted(paths); print("clips:", len(paths), flush=True)

ck = _resolve_wavlm_seed_tts_checkpoint(None, WAVLM_SEED_TTS_REPO_ID, WAVLM_SEED_TTS_FILENAME, WAVLM_SEED_TTS_SHA256)
wavlm = WavLMSeedTtsEmbedder(ck, WAVLM_BACKBONE_CONFIG_ID, dev, torch.float32)   # 与排行榜 SIM 完全相同的模型与预处理
ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/content/sb_ecapa", run_opts={"device": dev})
E = {"wavlm": [], "ecapa": []}
for i, p in enumerate(paths):
    a = os.path.join(EVAL, p)
    s = load_audio(a, sampling_rate=16000)[: 30 * 16000]
    E["wavlm"].append(wavlm([s])[0].numpy())
    w, _ = librosa.load(a, sr=16000)
    e = ecapa.encode_batch(torch.tensor(w)[None].to(dev)).squeeze().detach().cpu().numpy(); E["ecapa"].append(e / np.linalg.norm(e))
    if i % 200 == 0: print("emb", i, "/", len(paths), flush=True)
np.savez_compressed(f"{EVAL}/speaker_embeddings.npz", paths=np.array(paths), wavlm=np.stack(E["wavlm"]), ecapa=np.stack(E["ecapa"]))
idx = {p: i for i, p in enumerate(paths)}
emb = {k: np.stack(v) for k, v in E.items()}
summary = {}
for name, rs in rows.items():
    spk = name.split("_DATASET_")[1].split("-")[0]
    gts = [p for p in paths if p.startswith(f"gt_{spk}/")]
    out = {}
    for mk, M in emb.items():
        G = {os.path.basename(p)[:-4]: M[idx[p]] for p in gts}
        sp, sg, sl = [], [], []
        for r in rs:
            v = M[idx[r["audio_filepath"]]]
            sp.append(float(v @ M[idx[r["prompt_audio_filepath"]]]))
            if r.get("gt_audio_filepath"): sg.append(float(v @ M[idx[r["gt_audio_filepath"]]]))
            others = [g for k, g in G.items() if k != r["id"]]
            c = np.mean(others, 0); c /= np.linalg.norm(c); sl.append(float(v @ c))
        out[mk] = {"sim_prompt": round(float(np.mean(sp)), 4), "sim_centroid_loo": round(float(np.mean(sl)), 4),
                   **({"sim_gt": round(float(np.mean(sg)), 4)} if sg else {})}
    summary[name] = {"n": len(rs), **out}
    print(name, json.dumps(out), flush=True)
json.dump(summary, open(f"{EVAL}/similarity_summary.json", "w"), ensure_ascii=False, indent=1)
print("EMB DONE")
'''

def s6e_embeddings():
    run_py("speaker_embeddings", EMB_CODE, [str(EVAL)])

# ====================================================================== 7. package
def s7_package():
    with zipfile.ZipFile(OUT / "results_refs.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob("*"):
            if p.is_dir() or p.suffix == ".zip": continue
            zf.write(p, p.relative_to(OUT).as_posix())
    print("results_refs.zip", (OUT / "results_refs.zip").stat().st_size // 1_000_000, "MB")

# ====================================================================== main
if __name__ == "__main__":
    T0 = time.time()
    try:
        print("CONFIG:", CFG, flush=True)
        if not os.environ.get("DRY_RUN"):   # DRY_RUN=1：只检查数据、权重与任务清单，不装环境、不合成
            stage("0_gpu", s0_gpu, critical=True)
            stage("1_env", s1_env, critical=True)
        stage("2_data", s2_data, critical=True)
        stage("3_weights", s3_weights, critical=True)
        tests, hards = [], []
        for spk in SPEAKERS:
            for ref in refs_of(spk):
                T = test_items(spk, ref); r = ref["ref"]
                tests.append({"stage": f"5_{spk}_{r}_test_zs", "model": "gsv-v4_zeroshot", "s1": S1_V3, "s2": S2G_V4, "datasets": [T]})
                for k in SUBSETS:
                    tests.append({"stage": f"5_{spk}_{r}_test_{k}", "model": f"gsv-v4_lora{k}-ep{EP_MAX}", "s1": weights_of(spk, k, EP_MAX)[0],
                                  "s2": weights_of(spk, k, EP_MAX)[1], "datasets": [T]})
                if CFG["hard"]:
                    H = hard_items(spk, ref)
                    hards.append({"stage": f"5_{spk}_{r}_hard_zs", "model": "gsv-v4_zeroshot", "s1": S1_V3, "s2": S2G_V4, "datasets": [H]})
                    for k in HARD_SUBSETS:
                        hards.append({"stage": f"5_{spk}_{r}_hard_{k}", "model": f"gsv-v4_lora{k}-ep{EP_MAX}", "s1": weights_of(spk, k, EP_MAX)[0],
                                      "s2": weights_of(spk, k, EP_MAX)[1], "datasets": [H]})
        if CFG["hard"]: shutil.copy2("/content/hard30.txt", OUT / "hard30.txt")
        # 第一个任务串行预热（短的测试集任务）；之后长的难句任务先跑，尾部留短任务
        JOBS = tests[:1] + hards + tests[1:]
        print("合成任务数:", len(JOBS), "（测试集", len(tests), "，难例集", len(hards), "）", flush=True)
        if os.environ.get("DRY_RUN"):
            (OUT / "jobs_plan.json").write_text(json.dumps(JOBS, ensure_ascii=False, indent=1), "utf-8"); raise SystemExit("DRY_RUN")
        stage("5_infer_pool", infer_pool, JOBS)
        stage("6_eval_env", s6_eval_env)
        stage("6e_embeddings", s6e_embeddings)
        # Whisper（系统 Python）与 Paraformer（gsv 环境）互不依赖，同时跑以节省时间
        ths = [threading.Thread(target=stage, args=(n, f)) for n, f in [("6b_taskbook", s6b_taskbook), ("6c_paraformer", s6c_paraformer)]]
        for t in ths: t.start()
        for t in ths: t.join()
    finally:
        STATUS["total_min"] = round((time.time() - T0) / 60, 1); save_status()
        if not os.environ.get("DRY_RUN"): stage("7_package", s7_package)
        print("=== REF SENSITIVITY DONE ===", json.dumps(STATUS, ensure_ascii=False, indent=1), flush=True)
