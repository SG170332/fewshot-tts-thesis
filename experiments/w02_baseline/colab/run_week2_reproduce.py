#!/usr/bin/env python3
"""第二周基线实验固定复现脚本（Colab GPU 端运行）。
固定配置：
  - 仓库：RVC-Boss/GPT-SoVITS (commit 6d51ffc)
  - 数据：AISHELL-3 单说话人 SSB0005 5 分钟子集（59 句 / 302.1s）+ 3 条独立参考音频
  - 模型：GPT-SoVITS v2 官方默认参数（seed=1234, fp16, S2 8 epoch / bs=8, S1 15 epoch / bs=8）
  - 评测：FunASR (paraformer-zh) CER + 稳态 RTF
  - 产物：
      /content/outputs/results_bundle.zip   （experiment_report.json + 6 条对比合成音频）
      /content/outputs/weights_bundle.zip   （最终 S1 .ckpt + S2 .pth 微调权重）
"""
import glob
import json
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from pathlib import Path

WORK = Path("/content")
REPO = WORK / "GPT-SoVITS"
OUT = WORK / "outputs"
OUT.mkdir(parents=True, exist_ok=True)
PY = "/content/mamba/envs/gsv/bin/python"
COMMIT_SHA = "6d51ffc"
EXP_NAME = "aishell3_SSB0005_v2_default"
SEED = 1234


def sh(cmd, cwd=None, env=None):
    print(f"\n$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, cwd=cwd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")


def run_monitored(name, cmd, cwd, extra_env=None):
    env = os.environ.copy()
    env["PATH"] = "/content/mamba/envs/gsv/bin:" + env.get("PATH", "")
    env["PYTHONPATH"] = f"{REPO}:{REPO / 'GPT_SoVITS'}:" + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    if extra_env:
        env.update(extra_env)

    peak_mem = [0]
    stop = [False]

    def poll():
        while not stop[0]:
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                val = max(int(x.strip()) for x in out.splitlines() if x.strip())
                if val > peak_mem[0]:
                    peak_mem[0] = val
            except Exception:
                pass
            time.sleep(1.0)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.time()
    print(f"\n===== [{name}] START =====", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)
    stop[0] = True
    th.join(timeout=2)
    print(f"===== [{name}] EXIT={proc.returncode} | TIME={elapsed}s | PEAK_VRAM={peak_mem[0]} MiB =====", flush=True)
    if proc.returncode != 0:
        print("--- STDOUT (tail) ---\n", proc.stdout[-2000:], flush=True)
        print("--- STDERR (tail) ---\n", proc.stderr[-2000:], flush=True)
        raise RuntimeError(f"{name} failed with exit code {proc.returncode}")
    return {"elapsed_sec": elapsed, "peak_vram_mib": peak_mem[0]}


# 1. 记录 GPU 信息
gpu_info = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
    text=True,
).strip()
print("=== GPU INFO ===", gpu_info, flush=True)

# 2. 环境与预训练模型准备（支持已挂载 Google Drive 缓存复用）
setup_sh = rf"""
set -e
cd /content
if [ ! -f /content/micromamba ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba --strip-components=1
fi
export MAMBA_ROOT_PREFIX=/content/mamba
if [ ! -d /content/mamba/envs/gsv ]; then
  /content/micromamba create -y -n gsv -c conda-forge python=3.10 ffmpeg cmake make unzip
fi
if [ ! -d /content/GPT-SoVITS ]; then
  git clone https://github.com/RVC-Boss/GPT-SoVITS.git /content/GPT-SoVITS
  cd /content/GPT-SoVITS && git checkout {COMMIT_SHA}
fi
cd /content/GPT-SoVITS
export PATH="/content/mamba/envs/gsv/bin:$PATH"
PY=/content/mamba/envs/gsv/bin/python
PIP=/content/mamba/envs/gsv/bin/pip
if ! $PY -c 'import torch, torchaudio, librosa, pytorch_lightning, resampy, funasr' 2>/dev/null; then
  $PIP install -q torch torchaudio torchcodec --index-url https://download.pytorch.org/whl/cu126
  $PIP install -q -r extra-req.txt --no-deps
  $PIP install -q -r requirements.txt
  # 防止 requirements.txt 覆盖 torchaudio 的 CUDA 版本，并补齐 resampy
  $PIP install -q --force-reinstall --no-deps torchaudio --index-url https://download.pytorch.org/whl/cu126
  $PIP install -q resampy
fi

# 若挂载了 Google Drive 缓存则直接软链接，否则从 HF 下载
DRIVE_CACHE="/content/drive/MyDrive/GPT-SoVITS-Cache"
if [ -d "$DRIVE_CACHE/pretrained_models/gsv-v2final-pretrained" ] && [ ! -d GPT_SoVITS/pretrained_models/gsv-v2final-pretrained ]; then
  rm -rf GPT_SoVITS/pretrained_models
  ln -s "$DRIVE_CACHE/pretrained_models" GPT_SoVITS/pretrained_models
elif [ ! -d GPT_SoVITS/pretrained_models/gsv-v2final-pretrained ]; then
  curl -fL --retry 5 https://huggingface.co/XXXXRT/GPT-SoVITS-Pretrained/resolve/main/pretrained_models.zip -o pretrained_models.zip
  unzip -q -o pretrained_models.zip -d GPT_SoVITS && rm -f pretrained_models.zip
fi

if [ -d "$DRIVE_CACHE/G2PWModel" ] && [ ! -d GPT_SoVITS/text/G2PWModel ]; then
  ln -s "$DRIVE_CACHE/G2PWModel" GPT_SoVITS/text/G2PWModel
elif [ ! -d GPT_SoVITS/text/G2PWModel ]; then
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
$PY -c 'import torch, torchaudio; print("ENV READY | PyTorch:", torch.__version__, "| TorchAudio:", torchaudio.__version__, "| CUDA:", torch.cuda.get_device_name(0))'
"""
sh(setup_sh)

# 3. 解压 5 分钟数据集并重写标注路径
DATA_DIR = WORK / "data" / "aishell3_SSB0005"
DATA_DIR.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile("/content/aishell3_SSB0005_5min.zip", "r") as zf:
    zf.extractall(DATA_DIR)

wav_dir = DATA_DIR / "wavs"
active_list = DATA_DIR / "train_5min_active.list"
lines = []
for line in (DATA_DIR / "train_5min_colab.list").read_text("utf-8").splitlines():
    if not line.strip():
        continue
    parts = line.split("|")
    parts[0] = str(wav_dir / os.path.basename(parts[0]))
    assert os.path.exists(parts[0]), f"Missing wav: {parts[0]}"
    lines.append("|".join(parts))
active_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Dataset ready: {len(lines)} lines -> {active_list}", flush=True)

# 4. 预处理 (1A/1B/1C) + S2 (8 epoch) + S1 (15 epoch)
OPT_DIR = REPO / "logs" / EXP_NAME
OPT_DIR.mkdir(parents=True, exist_ok=True)
(REPO / "SoVITS_weights_v2").mkdir(exist_ok=True)
(REPO / "GPT_weights_v2").mkdir(exist_ok=True)

BERT_DIR = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_DIR = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
PRE_S2G = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"
PRE_S2D = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2D2333k.pth"
PRE_S1 = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"

metrics = {}

metrics["1a_get_text"] = run_monitored(
    "1A-get-text",
    [PY, "-s", "GPT_SoVITS/prepare_datasets/1-get-text.py"],
    REPO,
    {
        "inp_text": str(active_list),
        "inp_wav_dir": str(wav_dir),
        "exp_name": EXP_NAME,
        "opt_dir": str(OPT_DIR),
        "bert_pretrained_dir": BERT_DIR,
        "is_half": "True",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    },
)
p0 = OPT_DIR / "2-name2text-0.txt"
(OPT_DIR / "2-name2text.txt").write_text(p0.read_text("utf-8"), "utf-8")
p0.unlink()

metrics["1b_get_hubert"] = run_monitored(
    "1B-get-hubert",
    [PY, "-s", "GPT_SoVITS/prepare_datasets/2-get-hubert-wav32k.py"],
    REPO,
    {
        "inp_text": str(active_list),
        "inp_wav_dir": str(wav_dir),
        "exp_name": EXP_NAME,
        "opt_dir": str(OPT_DIR),
        "cnhubert_base_dir": HUBERT_DIR,
        "is_half": "True",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    },
)

metrics["1c_get_semantic"] = run_monitored(
    "1C-get-semantic",
    [PY, "-s", "GPT_SoVITS/prepare_datasets/3-get-semantic.py"],
    REPO,
    {
        "inp_text": str(active_list),
        "exp_name": EXP_NAME,
        "opt_dir": str(OPT_DIR),
        "pretrained_s2G": PRE_S2G,
        "s2config_path": "GPT_SoVITS/configs/s2.json",
        "is_half": "True",
        "i_part": "0",
        "all_parts": "1",
        "_CUDA_VISIBLE_DEVICES": "0",
    },
)
s0 = OPT_DIR / "6-name2semantic-0.tsv"
(OPT_DIR / "6-name2semantic.tsv").write_text("item_name\tsemantic_audio\n" + s0.read_text("utf-8"), "utf-8")
s0.unlink()

# S2 训练（官方 v2 默认：epochs=8, batch_size=8, fp16=True, seed=1234）
s2_cfg = json.loads((REPO / "GPT_SoVITS/configs/s2.json").read_text("utf-8"))
(OPT_DIR / "logs_s2_v2").mkdir(exist_ok=True)
s2_cfg["train"].update({
    "batch_size": 8,
    "epochs": 8,
    "text_low_lr_rate": 0.4,
    "pretrained_s2G": PRE_S2G,
    "pretrained_s2D": PRE_S2D,
    "if_save_latest": True,
    "if_save_every_weights": True,
    "save_every_epoch": 4,
    "gpu_numbers": "0",
    "grad_ckpt": False,
    "fp16_run": True,
    "seed": SEED,
})
s2_cfg["model"]["version"] = "v2"
s2_cfg["data"]["exp_dir"] = s2_cfg["s2_ckpt_dir"] = str(OPT_DIR)
s2_cfg["save_weight_dir"] = "SoVITS_weights_v2"
s2_cfg["name"] = EXP_NAME
s2_cfg["version"] = "v2"
tmp_s2 = OPT_DIR / "tmp_s2.json"
tmp_s2.write_text(json.dumps(s2_cfg, indent=2), "utf-8")
metrics["s2_train"] = run_monitored("S2-SoVITS-train", [PY, "-s", "GPT_SoVITS/s2_train.py", "--config", str(tmp_s2)], REPO)

# S1 训练（官方 v2 默认：epochs=15, batch_size=8, precision=16-mixed, seed=1234）
import yaml
s1_cfg = yaml.safe_load((REPO / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text("utf-8"))
(OPT_DIR / "logs_s1_v2").mkdir(exist_ok=True)
s1_cfg["train"].update({
    "batch_size": 8,
    "epochs": 15,
    "precision": "16-mixed",
    "seed": SEED,
    "save_every_n_epoch": 5,
    "if_save_every_weights": True,
    "if_save_latest": True,
    "if_dpo": False,
    "half_weights_save_dir": "GPT_weights_v2",
    "exp_name": EXP_NAME,
})
s1_cfg["pretrained_s1"] = PRE_S1
s1_cfg["train_semantic_path"] = str(OPT_DIR / "6-name2semantic.tsv")
s1_cfg["train_phoneme_path"] = str(OPT_DIR / "2-name2text.txt")
s1_cfg["output_dir"] = str(OPT_DIR / "logs_s1_v2")
tmp_s1 = OPT_DIR / "tmp_s1.yaml"
tmp_s1.write_text(yaml.dump(s1_cfg, default_flow_style=False), "utf-8")
metrics["s1_train"] = run_monitored(
    "S1-GPT-train",
    [PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(tmp_s1)],
    REPO,
    {"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"},
)

(OUT / "train_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), "utf-8")
(OUT / "gpu_info.txt").write_text(gpu_info + "\n", "utf-8")

# 5. 零样本 vs 默认微调推理评测（按数值 epoch 选取最终权重 + FunASR paraformer-zh 测 CER）
eval_code = r'''
import glob, json, os, re, sys, time
import numpy as np
import soundfile as sf
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
sys.path.insert(0, "/content/GPT-SoVITS")
sys.path.insert(0, "/content/GPT-SoVITS/GPT_SoVITS")
os.chdir("/content/GPT-SoVITS")

from GPT_SoVITS.TTS_infer_pack.TTS import TTS, TTS_Config
from funasr import AutoModel

OUT = Path("/content/outputs/synth")
OUT.mkdir(parents=True, exist_ok=True)

REF_WAV = "/content/data/aishell3_SSB0005/ref_clips/SSB00050065.wav"
REF_TXT = "创业板九十家新上市公司中。"
TEST_TEXTS = [
    "今天天气不错，我们准备在实验室完成语音合成模型的微调测试。",
    "基于少样本学习的个性化语音合成技术能够用极少数据克隆目标音色。",
    "请在保持自然语速的前提下，清晰准确地朗读这段中文测试文本。",
]

def epoch_num(path):
    m = re.search(r"[-_]e(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1

s1_ft = sorted(glob.glob("GPT_weights_v2/aishell3_SSB0005_v2_default*.ckpt"), key=epoch_num)[-1]
s2_ft = sorted(glob.glob("SoVITS_weights_v2/aishell3_SSB0005_v2_default*.pth"), key=epoch_num)[-1]
s1_zs = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s1bert25hz-5kh-longer-epoch=12-step=369668.ckpt"
s2_zs = "GPT_SoVITS/pretrained_models/gsv-v2final-pretrained/s2G2333k.pth"

def lev(a, b):
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]

def clean_zh(s):
    return re.sub(r"[\s，。！？、；：“”\"'（）()《》.,!?]", "", s)

asr = AutoModel(model="paraformer-zh", disable_update=True)

def run_eval(tag, s1_path, s2_path):
    cfg = TTS_Config("GPT_SoVITS/configs/tts_infer.yaml")
    cfg.t2s_weights_path = s1_path
    cfg.vits_weights_path = s2_path
    cfg.device = "cuda"
    cfg.is_half = True
    tts = TTS(cfg)
    results = []
    for idx, txt in enumerate(TEST_TEXTS):
        t0 = time.time()
        gen = tts.run({
            "text": txt, "text_lang": "zh", "ref_audio_path": REF_WAV,
            "prompt_text": REF_TXT, "prompt_lang": "zh", "seed": 1234,
            "top_k": 15, "top_p": 1.0, "temperature": 1.0, "text_split_method": "cut5"
        })
        sr, audio = next(gen)
        infer_sec = time.time() - t0
        wav_out = OUT / f"{tag}_{idx+1}.wav"
        sf.write(str(wav_out), audio, sr)
        dur = len(audio) / sr
        rtf = infer_sec / max(dur, 1e-6)
        res = asr.generate(input=str(wav_out))
        hyp = res[0]["text"] if res else ""
        ref_c, hyp_c = clean_zh(txt), clean_zh(hyp)
        cer = lev(ref_c, hyp_c) / max(len(ref_c), 1)
        results.append({
            "idx": idx + 1, "text": txt, "hyp_paraformer": hyp,
            "dur_sec": round(dur, 2), "infer_sec": round(infer_sec, 2),
            "rtf": round(rtf, 3), "cer_paraformer": round(cer, 4)
        })
    steady_rtfs = [r["rtf"] for r in results[1:]] or [r["rtf"] for r in results]
    return {
        "s1": s1_path, "s2": s2_path,
        "avg_rtf": round(float(np.mean([r["rtf"] for r in results])), 3),
        "steady_rtf": round(float(np.mean(steady_rtfs)), 3),
        "avg_cer_paraformer": round(float(np.mean([r["cer_paraformer"] for r in results])), 4),
        "samples": results,
    }

report = {
    "commit": "6d51ffc",
    "gpu": Path("/content/outputs/gpu_info.txt").read_text().strip(),
    "hyperparams": {
        "version": "v2", "seed": 1234, "fp16": True,
        "s2_epochs": 8, "s2_batch_size": 8,
        "s1_epochs": 15, "s1_batch_size": 8
    },
    "train": json.loads(Path("/content/outputs/train_metrics.json").read_text()),
    "eval_zero_shot": run_eval("zero_shot", s1_zs, s2_zs),
    "eval_finetuned": run_eval("finetuned", s1_ft, s2_ft),
}
Path("/content/outputs/experiment_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
print("=== FINAL EXPERIMENT REPORT ===")
print(json.dumps(report, indent=2, ensure_ascii=False))
'''
Path("/content/run_eval.py").write_text(eval_code, "utf-8")
env = os.environ.copy()
env["MPLBACKEND"] = "Agg"
env["PATH"] = "/content/mamba/envs/gsv/bin:" + env.get("PATH", "")
res = subprocess.run([PY, "/content/run_eval.py"], env=env, capture_output=True, text=True)
print(res.stdout, flush=True)
if res.returncode != 0:
    print("EVAL STDERR:", res.stderr[-2500:], flush=True)
    raise RuntimeError("Eval failed")

# 6. 打包报告+音频，并单独打包最终 S1/S2 微调权重
report_data = json.loads((OUT / "experiment_report.json").read_text("utf-8"))
s1_final = REPO / report_data["eval_finetuned"]["s1"]
s2_final = REPO / report_data["eval_finetuned"]["s2"]

with zipfile.ZipFile("/content/outputs/results_bundle.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write("/content/outputs/experiment_report.json", "experiment_report.json")
    for wav in sorted((OUT / "synth").glob("*.wav")):
        zf.write(wav, f"synth/{wav.name}")

with zipfile.ZipFile("/content/outputs/weights_bundle.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    zf.write(s1_final, f"GPT_weights_v2/{s1_final.name}")
    zf.write(s2_final, f"SoVITS_weights_v2/{s2_final.name}")

# 若挂载了 Google Drive，自动同步一份权重和报告
drive_out = Path("/content/drive/MyDrive/GPT-SoVITS-Outputs/week2_SSB0005_v2_default")
if Path("/content/drive/MyDrive").exists():
    drive_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2("/content/outputs/results_bundle.zip", drive_out / "results_bundle.zip")
    shutil.copy2("/content/outputs/weights_bundle.zip", drive_out / "weights_bundle.zip")
    print(f"Synced bundles to Google Drive: {drive_out}", flush=True)

print("=== ALL DONE ===", flush=True)
print("  results -> /content/outputs/results_bundle.zip", flush=True)
print("  weights -> /content/outputs/weights_bundle.zip", flush=True)
