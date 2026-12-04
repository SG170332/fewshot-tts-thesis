#!/usr/bin/env python3
"""第三周实验·第三轮（Colab GPU 端运行，由 run_week3c_colab.sh 调用）。

目的：把数据量对比从 1 个说话人扩到 3 个（任务书“3 位志愿者”以开源说话人代替），并补一项难句实验。
  A. 新增说话人 SSB0609（男，北方）、SSB0149（女，南方），各自 1/5/30 分钟嵌套子集，
     与第二轮相同的训练配置：SoVITS v4 LoRA rank 32、batch size 固定 1；GPT 全量微调 15 epoch。
     SoVITS 每个子集只训一次到最大 epoch，中途保存 2/8 等各档权重（省掉单独训 2 epoch 的卡时）。
     各自 50 句测试集：v4 零样本 + 各 LoRA + 真人录音清单。
  B. 难句实验：Seed-TTS-eval 难例集前 30 句，用各说话人自己的参考音频合成，
     比较 v4 零样本 / LoRA 5 分钟 / LoRA 30 分钟（取最大 epoch），看微调是否让难句更容易读错。
     若上传了第二轮的 weights_week3b.zip 和 SSB0005 子集包，SSB0005 也一并做。
  合成并行：同时跑多个合成进程（每句合成方式不变），由 infer_pool 调度；RTF 另做串行测量（rtf_serial.json）。
  C. 评测：排行榜口径（Qwen3-ASR CER、WavLM SIM、UTMOS）、Paraformer CER、
     任务书口径（Whisper large-v3 CER、ECAPA SECS、RTF）。
固定：GPT-SoVITS commit 6d51ffc，seed=1234，fp16。
产物（/content/outputs）：results_week3c.zip（清单/指标/日志/全部合成音频）、weights_week3c.zip
"""
import glob, json, os, re, shutil, subprocess, sys, threading, time, traceback, zipfile
from pathlib import Path

WORK = Path("/content"); REPO = WORK / "GPT-SoVITS"; OUT = WORK / "outputs"; EVAL = OUT / "eval"
OUT.mkdir(parents=True, exist_ok=True); EVAL.mkdir(parents=True, exist_ok=True)
PY = "/content/mamba/envs/gsv/bin/python"
COMMIT_SHA = "6d51ffc"; LB_COMMIT = "2cc0ea1"; SEED = 1234
SUBSETS = ["1min", "5min", "30min"]
DATA_ROOT = WORK / "data"

# ---------- logging: tee everything into outputs/run_week3c.log ----------
class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for f in self.s: f.write(x); f.flush()
    def flush(self):
        for f in self.s: f.flush()
_log = open(OUT / "run_week3c.log", "a", encoding="utf-8")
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



CFG = {"epochs": [2, 8]}
if os.path.exists("/content/week3c_config.json"):
    CFG.update(json.load(open("/content/week3c_config.json")))
EPOCHS = sorted(int(e) for e in CFG["epochs"]); EP_MAX = EPOCHS[-1]
import math
SAVE_EVERY = math.gcd(*EPOCHS)  # 只训一次到 EP_MAX，中途按此间隔存权重；学习率按 epoch 指数衰减、与总 epoch 数无关，所以第 2 个 epoch 的权重等同于单独训 2 个 epoch
NEW_SPK = ["SSB0609", "SSB0149"]
HARD_SUBSETS = ["5min", "30min"]
S2_BS = 1

BERT_DIR = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_DIR = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
S2G_V4 = "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"
S1_V3 = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
TRAIN = {}

def D(spk): return DATA_ROOT / spk.lower()
def BASE(spk): return REPO / "logs" / f"w3c_{spk.lower()}_base"

# ====================================================================== 2. data
def s2_data():
    have = []
    for spk in NEW_SPK + ["SSB0005"]:
        z = f"/content/aishell3_{spk}_subsets.zip"
        if not os.path.exists(z):
            if spk in NEW_SPK: raise FileNotFoundError(z)
            print("SSB0005 子集包未上传，难句实验不含 SSB0005"); continue
        d = D(spk); d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf: zf.extractall(d)
        for k in SUBSETS + ["test"]:
            src = d / (f"train_{k}.list" if k != "test" else "test.list")
            lines = []
            for l in src.read_text("utf-8").splitlines():
                if not l.strip(): continue
                p = l.split("|"); p[0] = str(d / p[0]); assert os.path.exists(p[0]), p[0]; lines.append("|".join(p))
            (d / f"{k}_abs.list").write_text("\n".join(lines) + "\n", "utf-8")
            print(spk, k, len(lines))
        shutil.copy2(d / "subsets_summary.json", OUT / f"subsets_summary_{spk}.json"); have.append(spk)
    return have

# ====================================================================== 3. preprocess（每个说话人 30 分钟全集一次）
def s3_preprocess(spk):
    B = BASE(spk); B.mkdir(parents=True, exist_ok=True)
    common = {"inp_text": D(spk) / "30min_abs.list", "inp_wav_dir": D(spk) / "wavs", "exp_name": B.name,
              "opt_dir": B, "is_half": "True", "i_part": "0", "all_parts": "1", "_CUDA_VISIBLE_DEVICES": "0"}
    TRAIN[f"{spk}_1a"] = run_monitored(f"{spk}-1A-get-text", [PY, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], {**common, "bert_pretrained_dir": BERT_DIR})
    p0 = B / "2-name2text-0.txt"; (B / "2-name2text.txt").write_text(p0.read_text("utf-8"), "utf-8"); p0.unlink()
    TRAIN[f"{spk}_1b"] = run_monitored(f"{spk}-1B-get-hubert", [PY, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], {**common, "cnhubert_base_dir": HUBERT_DIR})
    TRAIN[f"{spk}_1c"] = run_monitored(f"{spk}-1C-get-semantic", [PY, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
                                       {**common, "pretrained_s2G": S2G_V4, "s2config_path": "GPT_SoVITS/configs/s2.json"})
    s0 = B / "6-name2semantic-0.tsv"
    (B / "6-name2semantic.tsv").write_text("item_name\tsemantic_audio\n" + s0.read_text("utf-8"), "utf-8"); s0.unlink()
    print(spk, "preprocessed:", len(os.listdir(B / "4-cnhubert")), "hubert,", len(os.listdir(B / "5-wav32k")), "wav32k")

# ====================================================================== 4. train（与第二轮相同配置）
def make_subset_dir(spk, k, tag):
    B = BASE(spk)
    names = {os.path.basename(l.split("|")[0]) for l in (D(spk) / f"{k}_abs.list").read_text("utf-8").splitlines() if l.strip()}
    d = REPO / "logs" / f"w3c_{spk.lower()}_{k}{tag}"
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    t2 = [l for l in (B / "2-name2text.txt").read_text("utf-8").splitlines() if l.split("\t")[0] in names]
    (d / "2-name2text.txt").write_text("\n".join(t2) + "\n", "utf-8")
    sem = (B / "6-name2semantic.tsv").read_text("utf-8").splitlines()
    t6 = [sem[0]] + [l for l in sem[1:] if l.split("\t")[0] in names]
    (d / "6-name2semantic.tsv").write_text("\n".join(t6) + "\n", "utf-8")
    for sub in ["3-bert", "4-cnhubert", "5-wav32k"]: os.symlink(B / sub, d / sub)
    assert len(t2) == len(names) == len(t6) - 1, (spk, k, len(t2), len(names), len(t6))
    return d

def save_train(): (OUT / "train_metrics.json").write_text(json.dumps(TRAIN, indent=2, ensure_ascii=False), "utf-8")

def train_s2(spk, k, ep):
    d = make_subset_dir(spk, k, "_s2"); exp = f"w3c_{spk.lower()}_{k}"
    n = len([l for l in (d / "2-name2text.txt").read_text("utf-8").splitlines() if l.strip()])
    cfg = json.loads((REPO / "GPT_SoVITS/configs/s2.json").read_text("utf-8"))
    cfg["train"].update({"batch_size": S2_BS, "epochs": ep, "pretrained_s2G": S2G_V4, "pretrained_s2D": "",
                         "if_save_latest": True, "if_save_every_weights": True, "save_every_epoch": SAVE_EVERY, "gpu_numbers": "0",
                         "grad_ckpt": False, "lora_rank": "32", "fp16_run": True, "seed": SEED})
    cfg["model"]["version"] = "v4"; cfg["data"]["exp_dir"] = cfg["s2_ckpt_dir"] = str(d)
    cfg["save_weight_dir"] = "SoVITS_weights_v4"; cfg["name"] = exp; cfg["version"] = "v4"
    (d / "tmp_s2.json").write_text(json.dumps(cfg, indent=2), "utf-8"); (REPO / "SoVITS_weights_v4").mkdir(exist_ok=True)
    m = run_monitored(f"{spk}-S2-LoRA-{k}-to-ep{ep}", [PY, "-s", "GPT_SoVITS/s2_train_v3_lora.py", "--config", str(d / "tmp_s2.json")])
    m.update({"n_utts": n, "batch_size": S2_BS, "epochs": ep, "save_every": SAVE_EVERY, "lora_rank": 32,
              "weights": sorted(glob.glob(str(REPO / f"SoVITS_weights_v4/{exp}_e*.pth")))})
    TRAIN[f"{spk}_s2_{k}"] = m; save_train()

def train_s1(spk, k):
    import yaml
    d = make_subset_dir(spk, k, "_gpt"); exp = f"w3c_{spk.lower()}_{k}"
    s1 = yaml.safe_load((REPO / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text("utf-8"))
    s1["train"].update({"batch_size": 8, "epochs": 15, "precision": "16-mixed", "seed": SEED, "save_every_n_epoch": 15,
                        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
                        "half_weights_save_dir": "GPT_weights_v4", "exp_name": exp})
    s1["pretrained_s1"] = S1_V3; s1["train_semantic_path"] = str(d / "6-name2semantic.tsv")
    s1["train_phoneme_path"] = str(d / "2-name2text.txt"); s1["output_dir"] = str(d / "logs_s1_v4")
    (d / "tmp_s1.yaml").write_text(yaml.dump(s1, default_flow_style=False), "utf-8"); (REPO / "GPT_weights_v4").mkdir(exist_ok=True)
    m = run_monitored(f"{spk}-S1-GPT-{k}", [PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(d / "tmp_s1.yaml")],
                      {"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"})
    m.update({"batch_size": 8, "epochs": 15, "weights": latest(f"GPT_weights_v4/{exp}-*.ckpt")})
    TRAIN[f"{spk}_s1_{k}"] = m; save_train()

def w3b_weights():
    """第二轮的 SSB0005 权重（可选），只用于难句实验。"""
    z = "/content/weights_week3b.zip"
    if not os.path.exists(z) or not (D("SSB0005") / "ref_clips").exists(): return False
    with zipfile.ZipFile(z) as zf: zf.extractall(REPO)
    print("week3b weights:", sorted(glob.glob(str(REPO / "SoVITS_weights_v4/w3b_*.pth"))), sorted(glob.glob(str(REPO / "GPT_weights_v4/w3b_*.ckpt"))))
    return True

# ====================================================================== 5. inference items
def ref_of(spk):
    """各说话人的参考音频：第一条参考（SSB0005 沿用第二周的 0065）。"""
    refs = [l.split("|") for l in (D(spk) / "ref_clips.txt").read_text("utf-8").splitlines() if l.strip()]
    fn, txt = next((r for r in refs if r[0] == "SSB00050065.wav"), refs[0])
    pdir = EVAL / "prompts"; pdir.mkdir(exist_ok=True); shutil.copy2(D(spk) / "ref_clips" / fn, pdir / fn)
    return {"prompt_abs": str(pdir / fn), "prompt_rel": f"prompts/{fn}", "prompt_text": txt}

def test_items(spk):
    import soundfile as sf
    ref = ref_of(spk); g = EVAL / f"gt_{spk.lower()}"; g.mkdir(exist_ok=True); items = []
    for l in (D(spk) / "test_abs.list").read_text("utf-8").splitlines():
        if not l.strip(): continue
        p = l.split("|"); fid = os.path.basename(p[0])[:-4]; shutil.copy2(p[0], g / f"{fid}.wav")
        items.append({"id": fid, "text": p[3], **ref, "gt_rel": f"{g.name}/{fid}.wav"})
    name = f"{spk.lower()}-test{len(items)}"
    with open(EVAL / f"MODEL_real-recording_DATASET_{name}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({"audio_filepath": it["gt_rel"], "duration": round(sf.info(EVAL / it["gt_rel"]).duration, 3), "time": 0.0,
                                "text": it["text"], "pred_text": "", "prompt_audio_filepath": it["prompt_rel"], "id": it["id"]}, ensure_ascii=False) + "\n")
    return {"name": name, "items": items}

def hard_items(spk):
    ref = ref_of(spk); items = []
    for l in Path("/content/hard30.txt").read_text("utf-8").splitlines():
        if l.strip(): fid, txt = l.split("|", 1); items.append({"id": fid, "text": txt, **ref})
    return {"name": f"{spk.lower()}-hard30", "items": items}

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

def rtf_serial(spk):
    """并行合成会拉长每句耗时，RTF 单独串行测：零样本与 LoRA 30 分钟，各 20 句测试句。"""
    T = test_items(spk); T = {"name": f"{spk.lower()}-rtf20", "items": T["items"][:20]}
    d = OUT / "rtf_serial"; d.mkdir(exist_ok=True); res = {}
    for name, s1, s2 in [("gsv-v4_zeroshot", S1_V3, S2G_V4), (f"gsv-v4_lora30min-ep{EP_MAX}", *weights_of(spk, "30min", EP_MAX))]:
        if not (s1 and s2): continue
        run_infer(name, s1, s2, [T], eval_dir=d)
        rows = [json.loads(l) for l in (d / f"MODEL_{name}_DATASET_{T['name']}.jsonl").read_text("utf-8").splitlines() if l.strip()]
        res[name] = {"n": len(rows), "rtf_total": round(sum(r["time"] for r in rows) / sum(r["duration"] for r in rows), 4),
                     "rtf_mean": round(sum(r["time"] / r["duration"] for r in rows) / len(rows), 4)}
    allr = json.loads((OUT / "rtf_serial.json").read_text("utf-8")) if (OUT / "rtf_serial.json").exists() else {}
    allr[spk] = res; (OUT / "rtf_serial.json").write_text(json.dumps(allr, indent=2, ensure_ascii=False), "utf-8")
    print("RTF", spk, res, flush=True)

def latest(pattern):
    def ep(p):
        m = re.search(r"[-_]e(\d+)", os.path.basename(p)); return int(m.group(1)) if m else -1
    fs = sorted(glob.glob(str(REPO / pattern)), key=ep); return fs[-1] if fs else None

# ====================================================================== 6. metrics
def s6_eval_env():
    sh(f"""
set -e
pip install -q "transformers==5.25.1" accelerate speechbrain faster-whisper kaldialign zhconv num2words regex "datasets<4.0" soundfile librosa huggingface_hub
cd /content && ( [ -d open-tts-leaderboard ] || git clone -q https://github.com/huggingface/open-tts-leaderboard.git ) && cd open-tts-leaderboard && git checkout -q {LB_COMMIT}
python -c "import torch, transformers; print('EVAL ENV', torch.__version__, transformers.__version__, torch.cuda.is_available())"
""")

def manifests():
    return sorted(p for p in glob.glob(str(EVAL / "MODEL_*.jsonl")) if not p.endswith("_wavlm_seed_tts.jsonl"))

def s6a_leaderboard():
    L = "/content/open-tts-leaderboard/transformers"
    for m in manifests():
        sh(f'python {L}/transcribe.py --manifest_path "{m}" --asr_language zh --device cuda --dtype float16 --asr_batch_size 16')
    for m in manifests():
        sh(f'python {L}/score_similarity.py --manifest_path "{m}" --device cuda')
    sh(f'python {L}/score_utmos.py --manifest_paths ' + " ".join(f'"{m}"' for m in manifests()) + " --device cuda")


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
except Exception as e:
    print("faster-whisper GPU 失败，改用 CPU:", e, flush=True); asr = WhisperModel("large-v3", device="cpu", compute_type="int8")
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

def s6b_taskbook():
    (WORK / "taskbook_eval.py").write_text(TASKBOOK_CODE, "utf-8")
    p = subprocess.run(["python", str(WORK / "taskbook_eval.py"), str(EVAL)], capture_output=True, text=True)
    (OUT / "train_logs").mkdir(exist_ok=True)
    (OUT / "train_logs" / "EVAL-taskbook.log").write_text(p.stdout[-200000:] + "\n--- STDERR ---\n" + p.stderr[-200000:], "utf-8")
    print(p.stdout[-3000:], flush=True)
    if p.returncode != 0:
        print("--- STDERR ---\n", p.stderr[-5000:], flush=True); raise RuntimeError(f"taskbook eval failed ({p.returncode})")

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

def s6d_score():
    sys.path.insert(0, "/content/open-tts-leaderboard")
    from normalizer import eval_utils
    _, res = eval_utils.score_results(str(EVAL), language="zh", csv_only=True)
    (EVAL / "leaderboard_scores.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=str), "utf-8")
    for k, v in res.items(): print(k, {x: v.get(x) for x in ["metric", "wer", "cer_unnormalized", "sim", "utmos", "rtfx"]})


# ====================================================================== 7. package
def s7_package():
    with zipfile.ZipFile(OUT / "results_week3c.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob("*"):
            if p.is_dir() or p.suffix == ".zip": continue
            zf.write(p, p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(OUT / "weights_week3c.zip", "w", zipfile.ZIP_STORED) as zf:
        keep = [f for f in glob.glob(str(REPO / "SoVITS_weights_v4/w3c_*.pth")) if any(f"_e{e}_s" in os.path.basename(f) for e in EPOCHS)]
        for f in sorted(keep) + sorted(glob.glob(str(REPO / "GPT_weights_v4/w3c_*.ckpt"))):
            zf.write(f, os.path.relpath(f, REPO))
    for z in ["results_week3c.zip", "weights_week3c.zip"]:
        print(z, (OUT / z).stat().st_size // 1_000_000, "MB")

def weights_of(spk, k, ep):
    """取指定 epoch 的权重：新说话人来自本轮（一次训练中途保存），SSB0005 来自第二轮。"""
    if spk == "SSB0005":
        return latest(f"GPT_weights_v4/w3b_ssb0005_{k}-*.ckpt"), latest(f"SoVITS_weights_v4/w3b_ssb0005_{k}_ep{ep}_e{ep}_s*.pth")
    return latest(f"GPT_weights_v4/w3c_{spk.lower()}_{k}-*.ckpt"), latest(f"SoVITS_weights_v4/w3c_{spk.lower()}_{k}_e{ep}_s*.pth")

# ====================================================================== main
if __name__ == "__main__":
    T0 = time.time()
    try:
        print("CONFIG:", {"epochs": EPOCHS, "save_every": SAVE_EVERY, "new_speakers": NEW_SPK, "hard_subsets": HARD_SUBSETS}, flush=True)
        stage("0_gpu", s0_gpu, critical=True)
        stage("1_env", s1_env, critical=True)
        have = stage("2_data", s2_data, critical=True)
        for spk in NEW_SPK:
            stage(f"3_preprocess_{spk}", s3_preprocess, spk, critical=True)
            for k in SUBSETS:
                stage(f"4_{spk}_s1_{k}", train_s1, spk, k)
                stage(f"4_{spk}_s2_{k}_to_ep{EP_MAX}", train_s2, spk, k, EP_MAX)
        # 收集全部合成任务（测试集 + 难句），交给并行调度
        JOBS = []
        def add(stage_name, model, s1, s2, ds):
            if s1 and s2: JOBS.append({"stage": stage_name, "model": model, "s1": s1, "s2": s2, "datasets": [ds]})
            else: STATUS[stage_name] = {"ok": False, "error": f"weights missing s1={s1} s2={s2}"}; save_status()
        for spk in NEW_SPK:
            T = stage(f"5a_items_{spk}", test_items, spk, critical=True)
            add(f"5b_{spk}_infer_zs", "gsv-v4_zeroshot", S1_V3, S2G_V4, T)
            for k in SUBSETS:
                for ep in EPOCHS:
                    add(f"5c_{spk}_infer_{k}_ep{ep}", f"gsv-v4_lora{k}-ep{ep}", *weights_of(spk, k, ep), T)
        hard_spk = list(NEW_SPK)
        if "SSB0005" in (have or []) and stage("5d_load_w3b", w3b_weights): hard_spk.append("SSB0005")
        shutil.copy2("/content/hard30.txt", OUT / "hard30.txt")
        for spk in hard_spk:
            H = hard_items(spk)
            add(f"5e_{spk}_hard_zs", "gsv-v4_zeroshot", S1_V3, S2G_V4, H)
            for k in HARD_SUBSETS:
                add(f"5e_{spk}_hard_{k}", f"gsv-v4_lora{k}-ep{EP_MAX}", *weights_of(spk, k, EP_MAX), H)
        # 第一个任务串行预热，选一个短的测试集任务；之后长的难句任务先跑，尾部剩短任务，等待更短
        tests = [j for j in JOBS if "hard" not in j["datasets"][0]["name"]]; hards = [j for j in JOBS if j not in tests]
        JOBS = tests[:1] + hards + tests[1:]
        print("合成任务数:", len(JOBS), flush=True)
        stage("5_infer_pool", infer_pool, JOBS)
        for spk in NEW_SPK:
            stage(f"5f_rtf_serial_{spk}", rtf_serial, spk)
        stage("6_eval_env", s6_eval_env)
        stage("6a_leaderboard_metrics", s6a_leaderboard)
        stage("6b_taskbook", s6b_taskbook)
        stage("6c_paraformer", s6c_paraformer)
        stage("6d_score", s6d_score)
    finally:
        STATUS["total_min"] = round((time.time() - T0) / 60, 1); save_status()
        stage("7_package", s7_package)
        print("=== WEEK3C DONE ===", json.dumps(STATUS, ensure_ascii=False, indent=1), flush=True)
