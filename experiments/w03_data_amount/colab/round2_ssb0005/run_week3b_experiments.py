#!/usr/bin/env python3
"""第三周实验·第二轮（Colab GPU 端运行，由 run_week3b_colab.sh 调用）。

第一轮发现：官方 WebUI 的 SoVITS LoRA batch size = 显存GB//8，A100 上为 5，2 个 epoch 只训了 38/48/142 步，
LoRA 基本没学到东西。本轮把 batch size 固定为 1（与显卡无关），比较 2 个 epoch（官方默认）与 8 个 epoch，
只评测 SSB0005 测试集；零样本 benchmark 沿用第一轮结果。可选：上传第二周 v2 全量微调权重作对照。

（以下为第一轮说明，供参考）

做三件事：
  A. 数据量对比：AISHELL-3 SSB0005 嵌套 1/5/30 分钟子集，GPT-SoVITS v4 官方 LoRA 微调
     （SoVITS 部分 LoRA rank=32、2 epoch；GPT 部分全量微调 15 epoch），与 v2/v4 零样本对比。
  B. 标准 benchmark：Seed-TTS-eval 中文常规集 200 句 + 难例集 100 句（固定种子抽样），v2/v4 零样本。
  C. 评测：
     - 排行榜口径（HF Open TTS Leaderboard 原样代码，commit 2cc0ea1）：Qwen3-ASR-1.7B 转写 → CER；
       WavLM-Large+ECAPA（seed-tts-eval 官方 SIM 模型）→ SIM；UTMOS22 → 自动 MOS
     - 任务书口径：Whisper-large-v3 转写 → CER；ECAPA-TDNN（SpeechBrain）→ SECS；RTF
     - 与第二周对齐：Paraformer-zh → CER
固定：GPT-SoVITS commit 6d51ffc，seed=1234，fp16。
产物（/content/outputs）：
  results_week3.zip      清单/指标/日志 + SSB0005 全部合成音频
  bench_wavs_week3.zip   benchmark 合成音频
  weights_week3.zip      三个数据量的 v4 LoRA(SoVITS) + GPT 权重
"""
import glob, json, os, re, shutil, subprocess, sys, threading, time, traceback, zipfile
from pathlib import Path

WORK = Path("/content"); REPO = WORK / "GPT-SoVITS"; OUT = WORK / "outputs"; EVAL = OUT / "eval"
OUT.mkdir(parents=True, exist_ok=True); EVAL.mkdir(parents=True, exist_ok=True)
PY = "/content/mamba/envs/gsv/bin/python"
COMMIT_SHA = "6d51ffc"; LB_COMMIT = "2cc0ea1"; SEED = 1234
SUBSETS = ["1min", "5min", "30min"]
DATA = WORK / "data" / "ssb0005"; BENCH = WORK / "data" / "seedtts"

# ---------- logging: tee everything into outputs/run_week3.log ----------
class Tee:
    def __init__(self, *s): self.s = s
    def write(self, x):
        for f in self.s: f.write(x); f.flush()
    def flush(self):
        for f in self.s: f.flush()
_log = open(OUT / "run_week3.log", "a", encoding="utf-8")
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

# ====================================================================== 2. data
def s2_data():
    for z, d in [("/content/aishell3_SSB0005_subsets.zip", DATA), ("/content/seedtts_zh_subset.zip", BENCH)]:
        if not os.path.exists(z): print("skip (not uploaded):", z); continue
        d.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf: zf.extractall(d)
    for k in SUBSETS + ["test"]:
        src = DATA / (f"train_{k}.list" if k != "test" else "test.list")
        lines = []
        for l in src.read_text("utf-8").splitlines():
            if not l.strip(): continue
            p = l.split("|"); p[0] = str(DATA / p[0]); assert os.path.exists(p[0]), p[0]; lines.append("|".join(p))
        (DATA / f"{k}_abs.list").write_text("\n".join(lines) + "\n", "utf-8")
        print(k, len(lines))
    shutil.copy2(DATA / "subsets_summary.json", OUT / "subsets_summary.json")

# ====================================================================== 3. preprocess (30min 全集一次)
BERT_DIR = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_DIR = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
S2G_V4 = "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"
S1_V3 = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
S2G_V2 = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
S1_V2 = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
BASE = REPO / "logs" / "w3_ssb0005_base"
TRAIN = {}

def s3_preprocess():
    BASE.mkdir(parents=True, exist_ok=True)
    common = {"inp_text": DATA / "30min_abs.list", "inp_wav_dir": DATA / "wavs", "exp_name": "w3_ssb0005_base",
              "opt_dir": BASE, "is_half": "True", "i_part": "0", "all_parts": "1", "_CUDA_VISIBLE_DEVICES": "0"}
    TRAIN["1a_get_text"] = run_monitored("1A-get-text", [PY, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"], {**common, "bert_pretrained_dir": BERT_DIR})
    p0 = BASE / "2-name2text-0.txt"; (BASE / "2-name2text.txt").write_text(p0.read_text("utf-8"), "utf-8"); p0.unlink()
    TRAIN["1b_get_hubert"] = run_monitored("1B-get-hubert", [PY, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"], {**common, "cnhubert_base_dir": HUBERT_DIR})
    TRAIN["1c_get_semantic"] = run_monitored("1C-get-semantic", [PY, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
                                             {**common, "pretrained_s2G": S2G_V4, "s2config_path": "GPT_SoVITS/configs/s2.json"})
    s0 = BASE / "6-name2semantic-0.tsv"
    (BASE / "6-name2semantic.tsv").write_text("item_name\tsemantic_audio\n" + s0.read_text("utf-8"), "utf-8"); s0.unlink()
    n2 = len([l for l in (BASE / "2-name2text.txt").read_text("utf-8").splitlines() if l.strip()])
    n6 = len((BASE / "6-name2semantic.tsv").read_text("utf-8").splitlines()) - 1
    print("preprocessed:", n2, "texts,", n6, "semantic rows,", len(os.listdir(BASE / "4-cnhubert")), "hubert,", len(os.listdir(BASE / "5-wav32k")), "wav32k")

# ====================================================================== 4. train per subset (v4 官方 LoRA)
def make_subset_dir(k, tag=""):
    names = {os.path.basename(l.split("|")[0]) for l in (DATA / f"{k}_abs.list").read_text("utf-8").splitlines() if l.strip()}
    d = REPO / "logs" / f"w3b_ssb0005_{k}{tag}"
    if d.exists(): shutil.rmtree(d)
    d.mkdir(parents=True)
    t2 = [l for l in (BASE / "2-name2text.txt").read_text("utf-8").splitlines() if l.split("\t")[0] in names]
    (d / "2-name2text.txt").write_text("\n".join(t2) + "\n", "utf-8")
    sem = (BASE / "6-name2semantic.tsv").read_text("utf-8").splitlines()
    t6 = [sem[0]] + [l for l in sem[1:] if l.split("\t")[0] in names]
    (d / "6-name2semantic.tsv").write_text("\n".join(t6) + "\n", "utf-8")
    for sub in ["3-bert", "4-cnhubert", "5-wav32k"]:
        os.symlink(BASE / sub, d / sub)
    assert len(t2) == len(names) == len(t6) - 1, (k, len(t2), len(names), len(t6))
    print(f"subset {k}: {len(names)} utts"); return d

EPOCHS = [2, 8]
S2_BS = 1  # 固定，与显卡无关

def train_s2(k, ep):
    d = make_subset_dir(k, f"_ep{ep}"); exp = f"w3b_ssb0005_{k}_ep{ep}"
    n = len([l for l in (d / "2-name2text.txt").read_text("utf-8").splitlines() if l.strip()])
    cfg = json.loads((REPO / "GPT_SoVITS/configs/s2.json").read_text("utf-8"))
    cfg["train"].update({"batch_size": S2_BS, "epochs": ep, "pretrained_s2G": S2G_V4, "pretrained_s2D": "",
                         "if_save_latest": True, "if_save_every_weights": True, "save_every_epoch": ep, "gpu_numbers": "0",
                         "grad_ckpt": False, "lora_rank": "32", "fp16_run": True, "seed": SEED})
    cfg["model"]["version"] = "v4"; cfg["data"]["exp_dir"] = cfg["s2_ckpt_dir"] = str(d)
    cfg["save_weight_dir"] = "SoVITS_weights_v4"; cfg["name"] = exp; cfg["version"] = "v4"
    (d / "tmp_s2.json").write_text(json.dumps(cfg, indent=2), "utf-8"); (REPO / "SoVITS_weights_v4").mkdir(exist_ok=True)
    m = run_monitored(f"S2-v4-LoRA-{k}-ep{ep}", [PY, "-s", "GPT_SoVITS/s2_train_v3_lora.py", "--config", str(d / "tmp_s2.json")])
    m.update({"n_utts": n, "batch_size": S2_BS, "epochs": ep, "lora_rank": 32, "weights": latest(f"SoVITS_weights_v4/{exp}_*.pth")})
    TRAIN[f"s2_{k}_ep{ep}"] = m; (OUT / "train_metrics.json").write_text(json.dumps(TRAIN, indent=2, ensure_ascii=False), "utf-8")

def train_s1(k):
    import yaml
    d = make_subset_dir(k, "_gpt"); exp = f"w3b_ssb0005_{k}"
    s1 = yaml.safe_load((REPO / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text("utf-8"))
    s1["train"].update({"batch_size": 8, "epochs": 15, "precision": "16-mixed", "seed": SEED, "save_every_n_epoch": 15,
                        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
                        "half_weights_save_dir": "GPT_weights_v4", "exp_name": exp})
    s1["pretrained_s1"] = S1_V3; s1["train_semantic_path"] = str(d / "6-name2semantic.tsv")
    s1["train_phoneme_path"] = str(d / "2-name2text.txt"); s1["output_dir"] = str(d / "logs_s1_v4")
    (d / "tmp_s1.yaml").write_text(yaml.dump(s1, default_flow_style=False), "utf-8"); (REPO / "GPT_weights_v4").mkdir(exist_ok=True)
    m = run_monitored(f"S1-v4-GPT-{k}", [PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(d / "tmp_s1.yaml")],
                      {"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"})
    m.update({"batch_size": 8, "epochs": 15, "weights": latest(f"GPT_weights_v4/{exp}-*.ckpt")})
    TRAIN[f"s1_{k}"] = m; (OUT / "train_metrics.json").write_text(json.dumps(TRAIN, indent=2, ensure_ascii=False), "utf-8")

def w2_weights():
    z = "/content/w2_weights_bundle.zip"
    if not os.path.exists(z): return None, None
    d = WORK / "w2_weights"; d.mkdir(exist_ok=True)
    with zipfile.ZipFile(z) as zf: zf.extractall(d)
    g = sorted(glob.glob(str(d / "**/*.ckpt"), recursive=True)); v = sorted(glob.glob(str(d / "**/*.pth"), recursive=True))
    print("week2 weights:", g, v); return (g[-1] if g else None), (v[-1] if v else None)

# ====================================================================== 5. inference → 排行榜格式清单
INFER_CODE = r'''
import glob, json, os, re, sys, time, traceback
import soundfile as sf
sys.path.insert(0, "/content/GPT-SoVITS"); sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS"); os.chdir("/content/GPT-SoVITS")
from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
job = json.load(open(sys.argv[1]))
EVAL = job["eval_dir"]
cfg = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
cfg.t2s_weights_path = job["s1"]; cfg.vits_weights_path = job["s2"]; cfg.device = "cuda"; cfg.is_half = True
tts = TTS(cfg)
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
                print("FAILED", it["id"], e, flush=True); continue
            f.write(json.dumps({"audio_filepath": rel, "duration": round(dur, 3), "time": round(el, 3), "text": it["text"],
                                "pred_text": "", "prompt_audio_filepath": it["prompt_rel"], "id": it["id"],
                                **({"gt_audio_filepath": it["gt_rel"]} if it.get("gt_rel") else {})}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 20 == 0: print(job["model"], ds["name"], i, round(el, 2), "s", round(dur, 2), "s audio", flush=True)
print("INFER DONE", job["model"])
'''

def build_items():
    # SSB0005 测试集：30 句，提示音频固定为第二周的 SSB00050065
    pdir = EVAL / "prompts"; pdir.mkdir(exist_ok=True); gdir = EVAL / "gt_ssb0005"; gdir.mkdir(exist_ok=True)
    ref = DATA / "ref_clips" / "SSB00050065.wav"; shutil.copy2(ref, pdir / "SSB00050065.wav")
    ref_txt = [l.split("|")[1] for l in (DATA / "ref_clips.txt").read_text("utf-8").splitlines() if l.startswith("SSB00050065")][0]
    ssb = []
    for l in (DATA / "test_abs.list").read_text("utf-8").splitlines():
        if not l.strip(): continue
        p = l.split("|"); fid = os.path.basename(p[0])[:-4]; shutil.copy2(p[0], gdir / f"{fid}.wav")
        ssb.append({"id": fid, "text": p[3], "prompt_abs": str(pdir / "SSB00050065.wav"), "prompt_rel": "prompts/SSB00050065.wav",
                    "prompt_text": ref_txt, "gt_rel": f"gt_ssb0005/{fid}.wav"})
    # 真人录音本身也做成一份清单（ASR 误差下限 / SIM 上限参照）
    import soundfile as sf
    with open(EVAL / "MODEL_real-recording_DATASET_ssb0005-test30.jsonl", "w", encoding="utf-8") as f:
        for it in ssb:
            f.write(json.dumps({"audio_filepath": it["gt_rel"], "duration": round(sf.info(EVAL / it["gt_rel"]).duration, 3), "time": 0.0,
                                "text": it["text"], "pred_text": "", "prompt_audio_filepath": it["prompt_rel"], "id": it["id"]}, ensure_ascii=False) + "\n")
    # Seed-TTS-eval（第二轮不上传，跳过）
    if not (BENCH / "prompt-wavs").exists(): return ssb, [], []
    bdir = EVAL / "seedtts_prompts"
    if not bdir.exists(): shutil.copytree(BENCH / "prompt-wavs", bdir)
    def bench(lst):
        out = []
        for l in (BENCH / lst).read_text("utf-8").splitlines():
            if not l.strip(): continue
            fid, ptxt, pwav, txt = l.split("|")
            out.append({"id": fid, "text": txt, "prompt_abs": str(EVAL / "seedtts_prompts" / os.path.basename(pwav)),
                        "prompt_rel": f"seedtts_prompts/{os.path.basename(pwav)}", "prompt_text": ptxt})
        return out
    return ssb, bench("zh_meta_200.lst"), bench("zh_hard_100.lst")


def run_infer(model, s1, s2, datasets):
    job = {"model": model, "s1": s1, "s2": s2, "eval_dir": str(EVAL), "datasets": datasets}
    jp = OUT / f"job_{model}.json"; jp.write_text(json.dumps(job, ensure_ascii=False), "utf-8")
    (WORK / "infer.py").write_text(INFER_CODE, "utf-8")
    run_monitored(f"INFER-{model}", [PY, str(WORK / "infer.py"), str(jp)], {"version": "v2" if "v2" in model else "v4"})

def latest(pattern):
    def ep(p):
        m = re.search(r"[-_]e(\d+)", os.path.basename(p)); return int(m.group(1)) if m else -1
    fs = sorted(glob.glob(str(REPO / pattern)), key=ep); return fs[-1] if fs else None

# ====================================================================== 6. metrics
def s6_eval_env():
    sh(f"""
set -e
pip install -q "transformers==5.25.1" accelerate speechbrain kaldialign zhconv num2words regex "datasets<4.0" soundfile librosa huggingface_hub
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

TASKBOOK_CODE = r'''
import glob, json, os, sys, torch, numpy as np, librosa
sys.path.insert(0, "/content/open-tts-leaderboard")
from normalizer.eval_utils import cjk_normalizer
import kaldialign
from transformers import pipeline
from speechbrain.inference.speaker import EncoderClassifier
EVAL = sys.argv[1]
mans = sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl"))
asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", torch_dtype=torch.float16, device="cuda:0")
ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/content/sb_ecapa", run_opts={"device": "cuda"})
cache = {}
def emb(p):
    if p not in cache:
        w, _ = librosa.load(p, sr=16000); e = ecapa.encode_batch(torch.tensor(w)[None].cuda()).squeeze().cpu().numpy()
        cache[p] = e / np.linalg.norm(e)
    return cache[p]
def cer(ref, hyp):
    r, h = list(cjk_normalizer(ref, language="zh").replace(" ", "")), list(cjk_normalizer(hyp, language="zh").replace(" ", ""))
    return kaldialign.edit_distance(r, h)["total"] / max(len(r), 1), len(r)
out = {}
for m in mans:
    rows = [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()]
    res = []
    for r in rows:
        a = os.path.join(EVAL, r["audio_filepath"])
        hyp = asr(a, generate_kwargs={"language": "zh", "task": "transcribe"})["text"]
        c, n = cer(r["text"], hyp)
        d = {"id": r.get("id"), "whisper_large_v3": hyp, "cer_whisper": round(c, 4), "n_chars": n,
             "secs_ecapa_prompt": round(float(emb(a) @ emb(os.path.join(EVAL, r["prompt_audio_filepath"]))), 4),
             "rtf": round(r["time"] / r["duration"], 4) if r.get("duration") else None}
        if r.get("gt_audio_filepath"):
            d["secs_ecapa_gt"] = round(float(emb(a) @ emb(os.path.join(EVAL, r["gt_audio_filepath"]))), 4)
        res.append(d)
    tot = sum(x["n_chars"] for x in res)
    summ = {"n": len(res), "cer_whisper_micro": round(sum(x["cer_whisper"] * x["n_chars"] for x in res) / max(tot, 1), 4),
            "secs_ecapa_prompt": round(float(np.mean([x["secs_ecapa_prompt"] for x in res])), 4),
            "rtf_mean": round(float(np.mean([x["rtf"] for x in res if x["rtf"]])), 4) if any(x["rtf"] for x in res) else None}
    if any("secs_ecapa_gt" in x for x in res):
        summ["secs_ecapa_gt"] = round(float(np.mean([x["secs_ecapa_gt"] for x in res if "secs_ecapa_gt" in x])), 4)
    out[os.path.basename(m)] = {"summary": summ, "rows": res}
    print(os.path.basename(m), summ, flush=True)
json.dump(out, open(f"{EVAL}/taskbook_metrics.json", "w"), ensure_ascii=False, indent=1)
'''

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

def s6b_taskbook():
    (WORK / "taskbook_eval.py").write_text(TASKBOOK_CODE, "utf-8"); sh(f"python {WORK / 'taskbook_eval.py'} {EVAL}")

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
    with zipfile.ZipFile(OUT / "results_week3b.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob("*"):
            if p.is_dir() or p.suffix == ".zip": continue
            zf.write(p, p.relative_to(OUT).as_posix())
    with zipfile.ZipFile(OUT / "weights_week3b.zip", "w", zipfile.ZIP_STORED) as zf:
        for f in sorted(glob.glob(str(REPO / "SoVITS_weights_v4/w3b_*.pth")) + glob.glob(str(REPO / "GPT_weights_v4/w3b_*.ckpt"))):
            zf.write(f, os.path.relpath(f, REPO))
    for z in ["results_week3b.zip", "weights_week3b.zip"]:
        print(z, (OUT / z).stat().st_size // 1_000_000, "MB")

# ====================================================================== main
if __name__ == "__main__":
    T0 = time.time()
    try:
        stage("0_gpu", s0_gpu, critical=True)
        stage("1_env", s1_env, critical=True)
        stage("2_data", s2_data, critical=True)
        stage("3_preprocess", s3_preprocess, critical=True)
        for k in SUBSETS:
            stage(f"4_s1_{k}", train_s1, k)
            for ep in EPOCHS:
                stage(f"4_s2_{k}_ep{ep}", train_s2, k, ep)
        ssb, _, _ = stage("5a_items", build_items, critical=True)
        D_SSB = {"name": "ssb0005-test30", "items": ssb}
        stage("5b_infer_v4_zs", run_infer, "gsv-v4_zeroshot", S1_V3, S2G_V4, [D_SSB])
        for k in SUBSETS:
            s1 = latest(f"GPT_weights_v4/w3b_ssb0005_{k}-*.ckpt")
            for ep in EPOCHS:
                s2 = latest(f"SoVITS_weights_v4/w3b_ssb0005_{k}_ep{ep}_*.pth")
                if s1 and s2: stage(f"5d_infer_lora_{k}_ep{ep}", run_infer, f"gsv-v4_lora{k}-ep{ep}", s1, s2, [D_SSB])
                else: STATUS[f"5d_infer_lora_{k}_ep{ep}"] = {"ok": False, "error": f"weights missing s1={s1} s2={s2}"}; save_status()
        g2, v2 = stage("5e_w2_weights", w2_weights) or (None, None)
        if g2 and v2: stage("5e_infer_v2_ft5min", run_infer, "gsv-v2_ft5min-w2", g2, v2, [D_SSB])
        stage("6_eval_env", s6_eval_env)
        stage("6a_leaderboard_metrics", s6a_leaderboard)
        stage("6c_paraformer", s6c_paraformer)
        stage("6d_score", s6d_score)
    finally:
        STATUS["total_min"] = round((time.time() - T0) / 60, 1); save_status()
        stage("7_package", s7_package)
        print("=== WEEK3B DONE ===", json.dumps(STATUS, ensure_ascii=False, indent=1), flush=True)
