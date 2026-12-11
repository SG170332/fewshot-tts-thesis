#!/usr/bin/env python3
"""第四周：补齐实验（GPU 端运行，Kaggle 由 kaggle_wrapper.py 调用）。

1. 固定随机种子并重复实验（任务书基础要求 (4)）：同一 Kaggle T4、同一种子，各训练两次并逐个比较权重。
   - GPT 全量微调（官方 s1_train.py，第三周配置）：3 名说话人 × 5 分钟
   - GPT LoRA（学习率 1e-4，其余同 round2）：3 名说话人 × 5 分钟
   - SoVITS LoRA（第三周配置：rank 32、8 epoch、batch 1）：SSB0609 × 5 分钟
   每次训练记录耗时与显存峰值。全量 GPT 另与第三周（Colab A100）的权重比较。
2. 冻结 GPT 补 1 分钟档：GPT 用底模、SoVITS 用第三周 1 分钟 LoRA；3 人 × 参考 r1~r3，测试集。
3. GPT LoRA 扩到 3 名说话人：SSB0005、SSB0149 的 5 分钟档（第 1 次训练的权重），参考 r1~r3，测试集与难例集。
   SSB0609 的结果在 round2，同一种子同一 GPU，权重是否一致由第 1 项检验。
4. RTF 串行测量：SSB0609、参考 r1、测试集前 20 句，零样本 / 全量 GPT / 冻结 GPT / GPT LoRA（SoVITS 均为 5 分钟 LoRA），逐句串行合成。
5. 评测：与参考音频实验相同；任务书口径（Whisper large-v3 CER、ECAPA SECS）这一步修正了 CUDA 12 运行库路径。
固定：GPT-SoVITS commit 6d51ffc，seed=1234，fp16；合成参数与第三周相同。
产物（/content/outputs）：results_repeat.zip（清单、指标、嵌入、日志、合成音频、训练记录、权重比较、RTF）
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
_log = open(OUT / "run_repeat.log", "a", encoding="utf-8")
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
CFG = {"hard": True, "week3_ref": False, "infer_parallel": 4}
if os.path.exists("/content/ref_config.json"):
    CFG.update(json.load(open("/content/ref_config.json")))
SPEAKERS = ["SSB0005", "SSB0609", "SSB0149"]
SUBSETS = ["1min", "5min", "30min"]
HARD_SUBSETS = ["5min", "30min"]
EP_MAX = 8            # 第三周正式结果用 8 epoch
TRAIN = {}            # infer_pool 记录预热显存
S2G_V4 = "GPT_SoVITS/pretrained_models/gsv-v4-pretrained/s2Gv4.pth"
S1_V3 = "GPT_SoVITS/pretrained_models/s1v3.ckpt"
SPEAKERLAB_COMMIT = "065629c"
BERT_DIR = "GPT_SoVITS/pretrained_models/chinese-roberta-wwm-ext-large"
HUBERT_DIR = "GPT_SoVITS/pretrained_models/chinese-hubert-base"
SMOKE_SPK, SMOKE_K = "SSB0609", "5min"
LORA_LR = "1e-4"; RTF_SPK = "SSB0609"; S2_BS = 1
def BASE(spk): return REPO / "logs" / f"w4r_{spk.lower()}_base"
def save_train(): (OUT / "train_metrics.json").write_text(json.dumps(TRAIN, indent=2, ensure_ascii=False), "utf-8")

def D(spk): return DATA_ROOT / spk.lower()

def gpus():
    o = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"], text=True)
    return [tuple(int(x) for x in l.split(",")) for l in o.strip().splitlines()]

def find_input(name):
    """/content 下的输入：优先 name 本身（zip 或文件），否则同名去掉 .zip 的已解压目录（Kaggle 数据集会自动解压 zip）。"""
    p = WORK / name
    if p.exists(): return p
    d = WORK / name[:-4] if name.endswith(".zip") else None
    if d is not None and d.is_dir(): return d
    raise FileNotFoundError(str(p))

def unpack(src, dst):
    dst = Path(dst); dst.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        # 已解压的目录可能多包一层同名文件夹
        inner = [c for c in src.iterdir()]
        root = inner[0] if len(inner) == 1 and inner[0].is_dir() and inner[0].name == src.name else src
        shutil.copytree(root, dst, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(src) as zf: zf.extractall(dst)

# ====================================================================== 2. data
def s2_data():
    for spk in SPEAKERS:
        d = D(spk); unpack(find_input(f"aishell3_{spk}_subsets.zip"), d)
        lines = []
        for l in (d / "test.list").read_text("utf-8").splitlines():
            if not l.strip(): continue
            p = l.split("|"); p[0] = str(d / p[0]); assert os.path.exists(p[0]), p[0]; lines.append("|".join(p))
        (d / "test_abs.list").write_text("\n".join(lines) + "\n", "utf-8")
        print(spk, "test", len(lines))
        for k in SUBSETS:
            tl = []
            for l in (d / f"train_{k}.list").read_text("utf-8").splitlines():
                if not l.strip(): continue
                p = l.split("|"); p[0] = str(d / p[0]); assert os.path.exists(p[0]), p[0]; tl.append("|".join(p))
            (d / f"{k}_abs.list").write_text("\n".join(tl) + "\n", "utf-8")
    unpack(find_input("w4_refs_pack.zip"), DATA_ROOT / "refs")
    for spk in SPEAKERS:
        refs = refs_of(spk, with_r0=True); assert len(refs) == 4, (spk, refs)
        print(spk, "refs", [(r["ref"], os.path.basename(r["prompt_abs"])) for r in refs])
    if CFG["hard"]: find_input("hard30.txt")

# ====================================================================== 3. weights（第三周产物）
def s3_weights():
    for z in ["weights_week3b.zip", "weights_week3c.zip"]:
        unpack(find_input(z), REPO)
    found = {}
    for spk in SPEAKERS:
        for k in SUBSETS:
            s1, s2 = weights_of(spk, k, EP_MAX)
            if not (s1 and s2): raise FileNotFoundError(f"{spk} {k} ep{EP_MAX}: s1={s1} s2={s2}")
            found[f"{spk}_{k}"] = [os.path.basename(s1), os.path.basename(s2)]
    (OUT / "weights_used.json").write_text(json.dumps(found, indent=1), "utf-8"); print(json.dumps(found, indent=1))


# ====================================================================== 3b. 预处理与训练（与第三周 round3_3spk 相同）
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
    save_train()

def make_subset_dir(spk, k, tag):
    B = BASE(spk)
    names = {os.path.basename(l.split("|")[0]) for l in (D(spk) / f"{k}_abs.list").read_text("utf-8").splitlines() if l.strip()}
    d = REPO / "logs" / f"w4r_{spk.lower()}_{k}{tag}"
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

def s1_config(d, exp):
    import yaml
    s1 = yaml.safe_load((REPO / "GPT_SoVITS/configs/s1longer-v2.yaml").read_text("utf-8"))
    s1["train"].update({"batch_size": 8, "epochs": 15, "precision": "16-mixed", "seed": SEED, "save_every_n_epoch": 15,
                        "if_save_every_weights": True, "if_save_latest": True, "if_dpo": False,
                        "half_weights_save_dir": "GPT_weights_v4", "exp_name": exp})
    s1["pretrained_s1"] = S1_V3; s1["train_semantic_path"] = str(d / "6-name2semantic.tsv")
    s1["train_phoneme_path"] = str(d / "2-name2text.txt"); s1["output_dir"] = str(d / "logs_s1_v4")
    (d / "tmp_s1.yaml").write_text(yaml.dump(s1, default_flow_style=False), "utf-8"); (REPO / "GPT_weights_v4").mkdir(exist_ok=True)
    return d / "tmp_s1.yaml"

def train_s1_full(spk, k, tag=""):
    """官方全量微调，第三周配置，固定种子。"""
    d = make_subset_dir(spk, k, f"_full{tag}"); exp = f"w4r_{spk.lower()}_{k}_full{tag}"
    m = run_monitored(f"{spk}-S1-full-{k}{tag}", [PY, "-s", "GPT_SoVITS/s1_train.py", "--config_file", str(s1_config(d, exp))],
                      {"_CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"})
    m.update({"batch_size": 8, "epochs": 15, "weights": latest(f"GPT_weights_v4/{exp}-*.ckpt")})
    TRAIN[f"{spk}_s1full_{k}{tag}"] = m; save_train(); return m["weights"]

def train_s1_lora(spk, k, lr, tag=""):
    d = make_subset_dir(spk, k, f"_lora{lr}{tag}"); exp = f"w4r_{spk.lower()}_{k}_gptlora_lr{lr}{tag}"
    out = REPO / "GPT_weights_v4" / f"{exp}-e15.ckpt"
    m = run_monitored(f"{spk}-S1-LoRA-{k}-lr{lr}{tag}", [PY, "-s", str(WORK / "s1_train_lora.py"), "--config_file", str(s1_config(d, exp)),
                      "--out", str(out), "--rank", "8", "--alpha", "16", "--lr", lr], {"CUDA_VISIBLE_DEVICES": "0", "hz": "25hz"})
    meta = json.loads(Path(str(out) + ".json").read_text("utf-8")); m.update(meta)
    TRAIN[f"{spk}_s1lora_{k}_lr{lr}{tag}"] = m; save_train(); return str(out)

def train_s2(spk, k, tag):
    """SoVITS LoRA，第三周配置（rank 32、8 epoch、batch 1、fp16、seed 1234），只在最后一个 epoch 存权重。"""
    d = make_subset_dir(spk, k, f"_s2{tag}"); exp = f"w4r_{spk.lower()}_{k}_s2{tag}"
    cfg = json.loads((REPO / "GPT_SoVITS/configs/s2.json").read_text("utf-8"))
    cfg["train"].update({"batch_size": S2_BS, "epochs": EP_MAX, "pretrained_s2G": S2G_V4, "pretrained_s2D": "",
                         "if_save_latest": True, "if_save_every_weights": True, "save_every_epoch": EP_MAX, "gpu_numbers": "0",
                         "grad_ckpt": False, "lora_rank": "32", "fp16_run": True, "seed": SEED})
    cfg["model"]["version"] = "v4"; cfg["data"]["exp_dir"] = cfg["s2_ckpt_dir"] = str(d)
    cfg["save_weight_dir"] = "SoVITS_weights_v4"; cfg["name"] = exp; cfg["version"] = "v4"
    (d / "tmp_s2.json").write_text(json.dumps(cfg, indent=2), "utf-8"); (REPO / "SoVITS_weights_v4").mkdir(exist_ok=True)
    m = run_monitored(f"{spk}-S2-LoRA-{k}{tag}", [PY, "-s", "GPT_SoVITS/s2_train_v3_lora.py", "--config", str(d / "tmp_s2.json")])
    w = sorted(glob.glob(str(REPO / f"SoVITS_weights_v4/{exp}_e{EP_MAX}_*.pth")))
    assert w, f"没有找到 {exp} 的 SoVITS 权重"
    m.update({"batch_size": S2_BS, "epochs": EP_MAX, "lora_rank": 32, "weights": w[-1]})
    TRAIN[f"{spk}_s2_{k}{tag}"] = m; save_train(); return w[-1]

CMP_CODE = r"""
import json, os, sys, torch
# SoVITS 权重的 config 是 GPT_SoVITS/utils.py 的 HParams 对象，反序列化需要能导入 utils
GSV = os.environ.get("GSV_ROOT", "/content/GPT-SoVITS")
sys.path[:0] = [GSV, os.path.join(GSV, "GPT_SoVITS")]
import io
def W(p):
    # SoVITS 权重由 process_ckpt.my_save2 保存，文件头两字节改成了版本号，读取时换回 "PK"（同 process_ckpt.load_sovits_new）
    raw = open(p, "rb").read()
    if raw[:2] != b"PK" and p.endswith(".pth"): raw = b"PK" + raw[2:]
    o = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    return o["weight"] if isinstance(o, dict) and "weight" in o else o
a, b = W(sys.argv[1]), W(sys.argv[2])
ts = [k for k in sorted(set(a) & set(b), key=str) if torch.is_tensor(a[k]) and torch.is_tensor(b[k])]
same = sum(1 for k in ts if torch.equal(a[k], b[k]))
d = max((float((a[k].float() - b[k].float()).abs().max()) for k in ts), default=0.0)
r = {"a": sys.argv[1].split("/")[-1], "b": sys.argv[2].split("/")[-1], "tensors": len(ts), "identical_tensors": same, "max_abs_diff": d}
print(json.dumps(r)); json.dump(r, open(sys.argv[3], "w"), indent=1)
"""
REPEAT = {}

def cmp(name, a, b):
    (WORK / "cmp.py").write_text(CMP_CODE, "utf-8"); f = OUT / "repeat" / f"{name}.json"; f.parent.mkdir(exist_ok=True)
    try:
        sh(f"cd {REPO} && {PY} {WORK / 'cmp.py'} {a} {b} {f}")
    except Exception as e:
        print("权重比较失败（不影响后续阶段）:", name, e, flush=True); REPEAT[name] = {"error": str(e)[:300]}; return
    REPEAT[name] = json.loads(f.read_text("utf-8")); (OUT / "repeat_check.json").write_text(json.dumps(REPEAT, indent=1), "utf-8")

def s4_repeat():
    for spk in SPEAKERS: s3_preprocess(spk)
    loras = {}
    for spk in SPEAKERS:
        fa, fb = train_s1_full(spk, "5min", "_a"), train_s1_full(spk, "5min", "_b")
        cmp(f"{spk}_gpt_full_5min_T4a_vs_T4b", fa, fb)
        cmp(f"{spk}_gpt_full_5min_T4a_vs_week3A100", fa, weights_of(spk, "5min", EP_MAX)[0])
        la, lb = train_s1_lora(spk, "5min", LORA_LR, "_a"), train_s1_lora(spk, "5min", LORA_LR, "_b")
        cmp(f"{spk}_gpt_lora_5min_T4a_vs_T4b", la, lb); loras[spk] = la
    sa, sb = train_s2(RTF_SPK, "5min", "_a"), train_s2(RTF_SPK, "5min", "_b")
    cmp(f"{RTF_SPK}_sovits_lora_5min_T4a_vs_T4b", sa, sb)
    return loras

def rtf_serial(loras):
    """并行合成会拉长每句耗时，RTF 单独串行测：参考 r1、测试集前 20 句，四种 GPT 处理方式。"""
    spk = RTF_SPK; ref = [r for r in refs_of(spk, with_r0=False) if r["ref"] == "r1"][0]
    T = test_items(spk, ref); T = {**T, "name": f"{spk.lower()}-rtf20-r1", "items": T["items"][:20]}
    d = OUT / "rtf_serial"; d.mkdir(exist_ok=True); res = {}
    s1f, s2 = weights_of(spk, "5min", EP_MAX)
    for name, s1, s2x in [("gsv-v4_zeroshot", S1_V3, S2G_V4), ("gsv-v4_lora5min-ep8", s1f, s2),
                          ("gsv-v4_lora5min-ep8-frzgpt", S1_V3, s2), (f"gsv-v4_lora5min-ep8-gptlora-lr{LORA_LR}", loras[spk], s2)]:
        run_infer(name, s1, s2x, [T], eval_dir=d, gpu=0)
        rows = [json.loads(l) for l in (d / f"MODEL_{name}_DATASET_{T['name']}.jsonl").read_text("utf-8").splitlines() if l.strip()]
        res[name] = {"n": len(rows), "rtf_total": round(sum(r["time"] for r in rows) / sum(r["duration"] for r in rows), 4),
                     "rtf_mean": round(sum(r["time"] / r["duration"] for r in rows) / len(rows), 4)}
    (OUT / "rtf_serial.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), "utf-8"); print("RTF", res, flush=True)

# ====================================================================== 4. items
def refs_of(spk, with_r0):
    """r0：第三周所用参考；r1~r3：随机抽取。来自 w4_refs_pack.zip 的 <说话人>/refs.txt。"""
    rd = DATA_ROOT / "refs" / spk; out = []
    for l in (rd / "refs.txt").read_text("utf-8").splitlines():
        if not l.strip(): continue
        tag, fn, txt = l.split("|", 2)
        if tag == "r0" and not with_r0: continue
        pdir = EVAL / "prompts"; pdir.mkdir(exist_ok=True); shutil.copy2(rd / fn, pdir / fn)
        out.append({"ref": tag, "prompt_abs": str(pdir / fn), "prompt_rel": f"prompts/{fn}", "prompt_text": txt})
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
    for l in Path(find_input("hard30.txt")).read_text("utf-8").splitlines():
        if l.strip(): fid, txt = l.split("|", 1); items.append({"id": fid, "text": txt, **r})
    return {"name": f"{spk.lower()}-hard30-{ref['ref']}", "items": items}

# ====================================================================== 5. 合成（与第三周相同的单句合成）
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


def run_infer(model, s1, s2, datasets, eval_dir=None, gpu=0):
    job = {"model": model, "s1": s1, "s2": s2, "eval_dir": str(eval_dir or EVAL), "datasets": datasets}
    tag = f"{model}__{datasets[0]['name']}"
    jp = OUT / "jobs" / f"job_{tag}.json"; jp.parent.mkdir(exist_ok=True); jp.write_text(json.dumps(job, ensure_ascii=False), "utf-8")
    (WORK / "infer.py").write_text(INFER_CODE, "utf-8")
    m = run_monitored(f"INFER-{tag}", [PY, str(WORK / "infer.py"), str(jp)], {"version": "v4", "CUDA_VISIBLE_DEVICES": str(gpu)})
    TRAIN["_warmup_peak_mib"] = m.get("peak_vram_mib", 0); return m

# ---------------------------------------------------------------------- 并行合成调度（支持多 GPU）
# 每句的合成方式与串行完全相同，只是同时跑多个进程。
#  - 先在 GPU 0 上串行跑 1 个任务预热（建好 jieba/G2PW/语言检测等缓存）并测出单进程显存峰值
#  - 每张卡的并发上限 = (该卡总显存 - 2 GB) // 单进程显存；全局并发不超过 infer_parallel
#  - 准入：所选卡的实际空闲显存够；可用内存 >= 6 GB；上一个启动的任务已打印 MODEL LOADED（或已过 120 s）
#  - 新任务放到当前任务最少的卡上；失败整体重试，最多 3 次；OOM 后该卡并发上限减 1
#  - 并行时每句耗时会被拉长，本实验不计算 RTF
PAR_MAX = int(CFG.get("infer_parallel", 4))
RAM_PER_JOB_MIB, SAFETY_MIB, LOAD_WAIT, JOB_TIMEOUT, MAX_TRIES = 6000, 2048, 120, 3600, 3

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
    first, queue = jobs[0], list(jobs[1:])
    t0 = time.time()
    try:
        run_infer(first["model"], first["s1"], first["s2"], first["datasets"], gpu=0); ok = True
    except Exception as e:
        ok = False; print("warm-up failed, 后续改为串行:", e, flush=True)
    rec[first["stage"]] = {"ok": ok, "sec": round(time.time() - t0, 1), "gpu": 0, "tries": 1,
                           "rows": _manifest_rows(first), "items": sum(len(d["items"]) for d in first["datasets"])}
    STATUS[first["stage"]] = rec[first["stage"]]; save_status()
    if not ok: queue.insert(0, first)
    per_job = int(max(int(TRAIN.get("_warmup_peak_mib", 0) or 0), 3000) * 1.15)
    G = gpus()
    cap = {g: (1 if not ok else max(1, (total - SAFETY_MIB) // per_job)) for g, _, total in G}
    if not ok: cap = {G[0][0]: 1}
    print(f"[pool] per_job≈{per_job} MiB, gpus={G}, cap={cap}, global_max={PAR_MAX}, queue={len(queue)}", flush=True)
    running = {}   # pid -> (proc, job, t_start, logf, logpath, gpu)
    last_launch = None
    tries = {j["stage"]: (1 if j is first else 0) for j in jobs}
    while queue or running:
        for pid, (pr, j, ts, lf, lp, g) in list(running.items()):
            rc = pr.poll()
            if rc is None and time.time() - ts > JOB_TIMEOUT:
                pr.kill(); pr.wait(); rc = -9; print(f"[pool] timeout {j['stage']}", flush=True)
            if rc is None: continue
            lf.close(); del running[pid]
            log = Path(lp).read_text("utf-8", errors="ignore")
            items = sum(len(d["items"]) for d in j["datasets"]); rows = _manifest_rows(j)
            oom = rc == 3 or "out of memory" in log.lower()
            if rc == 0:
                rec[j["stage"]] = {"ok": True, "sec": round(time.time() - ts, 1), "gpu": g, "tries": tries[j["stage"]], "rows": rows, "items": items,
                                   **({"warning": f"{items - rows} 句合成失败"} if rows < items else {})}
                print(f"[pool] done {j['stage']} on gpu{g} {rows}/{items} in {rec[j['stage']]['sec']}s", flush=True)
            elif tries[j["stage"]] < MAX_TRIES:
                if oom: cap[g] = max(1, cap[g] - 1)
                print(f"[pool] retry {j['stage']} (rc={rc}, oom={oom}) → cap={cap}", flush=True)
                queue.append(j)
            else:
                rec[j["stage"]] = {"ok": False, "error": f"rc={rc} oom={oom}，见 train_logs/INFER-{_job_tag(j)}.log", "tries": tries[j["stage"]]}
                print(f"[pool] FAILED {j['stage']}", flush=True)
            if j["stage"] in rec: STATUS[j["stage"]] = rec[j["stage"]]; save_status()
        while queue and len(running) < PAR_MAX:
            if last_launch is not None:
                lp_last, t_last = last_launch
                if "MODEL LOADED" not in Path(lp_last).read_text("utf-8", errors="ignore") and time.time() - t_last < LOAD_WAIT: break
            if ram_avail_mib() < RAM_PER_JOB_MIB: break
            load = {g: sum(1 for v in running.values() if v[5] == g) for g in cap}
            free = {g: f for g, f, _ in gpus()}
            cand = [g for g in cap if load[g] < cap[g] and free.get(g, 0) >= per_job * 0.8]
            if not cand: break
            g = min(cand, key=lambda x: (load[x], x))
            j = queue.pop(0); tries[j["stage"]] += 1
            tag = _job_tag(j); jp = OUT / "jobs" / f"job_{tag}.json"
            jp.write_text(json.dumps({"model": j["model"], "s1": j["s1"], "s2": j["s2"], "eval_dir": str(EVAL), "datasets": j["datasets"]}, ensure_ascii=False), "utf-8")
            lp = OUT / "train_logs" / f"INFER-{tag}.log"; lf = open(lp, "w", encoding="utf-8")
            pr = subprocess.Popen([PY, str(WORK / "infer.py"), str(jp)], cwd=str(REPO), env=gsv_env({"version": "v4", "CUDA_VISIBLE_DEVICES": str(g)}),
                                  stdout=lf, stderr=subprocess.STDOUT)
            running[pr.pid] = (pr, j, time.time(), lf, str(lp), g); last_launch = (str(lp), time.time())
            print(f"[pool] start {j['stage']} on gpu{g} (try {tries[j['stage']]}), running={len(running)}, free={free[g]} MiB", flush=True)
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


def s6c_paraformer(gpu=0):
    (WORK / "paraformer_eval.py").write_text(PARAFORMER_CODE, "utf-8")
    run_monitored("EVAL-paraformer", [PY, str(WORK / "paraformer_eval.py"), str(EVAL)], {"CUDA_VISIBLE_DEVICES": str(gpu)})

def s6_eval_env():
    sh(f"""
set -e
pip install -q "transformers==5.25.1" accelerate speechbrain faster-whisper kaldialign regex zhconv soundfile librosa huggingface_hub nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'
python -c "import torchaudio" 2>/dev/null || pip install -q torchaudio
cd /content && ( [ -d open-tts-leaderboard ] || git clone -q https://github.com/huggingface/open-tts-leaderboard.git ) && cd open-tts-leaderboard && git checkout -q {LB_COMMIT}
cd /content && ( [ -d 3D-Speaker ] || git clone -q https://github.com/modelscope/3D-Speaker.git ) && cd 3D-Speaker && git checkout -q {SPEAKERLAB_COMMIT}
python -c "import torch, transformers; print('EVAL ENV', torch.__version__, transformers.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
""")

def cuda12_env(gpu=0):
    """faster-whisper（CTranslate2）需要 CUDA 12 的 cublas/cudnn。nvidia.cublas.lib 是命名空间包，没有 __file__，
    要从 __path__ 取目录（参考音频实验在这里出错，后由 thesis-w4-taskbook 补跑）。先试 pip 装的运行库，不行再用系统自带的。"""
    probe = ("import numpy as np; from faster_whisper import WhisperModel; m=WhisperModel('tiny', device='cuda', compute_type='float16');"
             "list(m.transcribe(np.zeros(16000, np.float32), language='zh')[0]); print('GPU OK')")
    for use_pip in (True, False):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        if use_pip:
            p = subprocess.run(["python", "-c", "import nvidia.cublas.lib as a,nvidia.cudnn.lib as b;"
                                "print(list(a.__path__)[0]+':'+list(b.__path__)[0])"], capture_output=True, text=True)
            if p.returncode != 0 or not p.stdout.strip(): continue
            env["LD_LIBRARY_PATH"] = p.stdout.strip() + ":" + env.get("LD_LIBRARY_PATH", "")
        q = subprocess.run(["python", "-c", probe], env=env, capture_output=True, text=True)
        print(f"[cuda12] pip_libs={use_pip}:", q.stdout.strip()[-200:], q.stderr.strip()[-300:], flush=True)
        if q.returncode == 0 and "GPU OK" in q.stdout: return env
    raise RuntimeError("faster-whisper 无法使用 GPU")

def run_py(name, code, args, env=None):
    path = WORK / f"{name}.py"; path.write_text(code, "utf-8")
    p = subprocess.run(["python", str(path), *args], capture_output=True, text=True, env=env)
    (OUT / "train_logs").mkdir(exist_ok=True)
    (OUT / "train_logs" / f"EVAL-{name}.log").write_text(p.stdout[-200000:] + "\n--- STDERR ---\n" + p.stderr[-200000:], "utf-8")
    print(p.stdout[-3000:], flush=True)
    if p.returncode != 0:
        print("--- STDERR ---\n", p.stderr[-5000:], flush=True); raise RuntimeError(f"{name} failed ({p.returncode})")

def s6b_taskbook(gpu=0):
    run_py("taskbook_eval", TASKBOOK_CODE, [str(EVAL)], env=cuda12_env(gpu))

EMB_CODE = r'''
"""对全部清单涉及的音频（合成、参考、真人录音）提取三种说话人嵌入并保存；同时给出各清单的三种平均相似度。"""
import glob, json, os, sys
import numpy as np, torch
sys.path.insert(0, "/content")
from speaker_embedders import load_models
EVAL = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = "/content/pretrained_eres2netv2.ckpt" if os.path.exists("/content/pretrained_eres2netv2.ckpt") else "/content/models/pretrained_eres2netv2.ckpt"
M = load_models("/content/open-tts-leaderboard", "/content/3D-Speaker", ck, dev, ecapa_savedir="/content/sb_ecapa")
mans = sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl"))
rows = {os.path.basename(m): [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()] for m in mans}
paths = set()
for rs in rows.values():
    for r in rs:
        for k in ("audio_filepath", "prompt_audio_filepath", "gt_audio_filepath"):
            if r.get(k): paths.add(r[k])
paths |= {os.path.relpath(p, EVAL) for p in glob.glob(f"{EVAL}/gt_*/*.wav")}
paths = sorted(paths); print("clips:", len(paths), "device:", dev, flush=True)
emb = {}
for name, m in M.items():
    E = []
    for i, p in enumerate(paths):
        E.append(m.embed(os.path.join(EVAL, p)))
        if i % 500 == 0: print(name, i, "/", len(paths), flush=True)
    emb[name] = np.stack(E)
np.savez_compressed(f"{EVAL}/speaker_embeddings.npz", paths=np.array(paths), **emb)
idx = {p: i for i, p in enumerate(paths)}
summary = {}
for name, rs in rows.items():
    spk = name.split("_DATASET_")[1].split("-")[0]
    gts = [p for p in paths if p.startswith(f"gt_{spk}/")]
    out = {}
    for mk, X in emb.items():
        G = {os.path.basename(p)[:-4]: X[idx[p]] for p in gts}
        sp, sg, sl = [], [], []
        for r in rs:
            v = X[idx[r["audio_filepath"]]]
            sp.append(float(v @ X[idx[r["prompt_audio_filepath"]]]))
            if r.get("gt_audio_filepath"): sg.append(float(v @ X[idx[r["gt_audio_filepath"]]]))
            c = np.mean([g for k, g in G.items() if k != r["id"]], 0); c /= np.linalg.norm(c); sl.append(float(v @ c))
        out[mk] = {"sim_prompt": round(float(np.mean(sp)), 4), "sim_centroid_loo": round(float(np.mean(sl)), 4),
                   **({"sim_gt": round(float(np.mean(sg)), 4)} if sg else {})}
    summary[name] = {"n": len(rs), **out}
    print(name, json.dumps(out), flush=True)
json.dump(summary, open(f"{EVAL}/similarity_summary.json", "w"), ensure_ascii=False, indent=1)
print("EMB DONE")
'''

def s6e_embeddings(gpu=0):
    find_input("speaker_embedders.py")   # 与 fewshot_tts/speaker.py 相同的文件，随运行包上传到 /content
    try:
        find_input("pretrained_eres2netv2.ckpt")
    except FileNotFoundError:
        sys.path.insert(0, str(WORK)); from speaker_embedders import ensure_eres2netv2
        ensure_eres2netv2(str(WORK / "models" / "pretrained_eres2netv2.ckpt"))
    run_py("speaker_embeddings", EMB_CODE, [str(EVAL)], env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))

# ====================================================================== 7. package
def s7_package():
    with zipfile.ZipFile(OUT / "results_repeat.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for p in OUT.rglob("*"):
            if p.is_dir() or p.suffix == ".zip": continue
            zf.write(p, p.relative_to(OUT).as_posix())
        for p in glob.glob(str(REPO / "GPT_weights_v4" / "w4r_*.json")):
            zf.write(p, "weights_meta/" + os.path.basename(p))
    print("results_repeat.zip", (OUT / "results_repeat.zip").stat().st_size // 1_000_000, "MB")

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
        find_input("s1_train_lora.py"); find_input("gpt_lora.py")
        loras = stage("4_repeat", s4_repeat, critical=True)
        tests, hards = [], []
        for spk in SPEAKERS:
            for ref in refs_of(spk, with_r0=False):
                r = ref["ref"]; T = test_items(spk, ref)
                _, s2_1 = weights_of(spk, "1min", EP_MAX)
                tests.append({"stage": f"5_{spk}_{r}_test_1min_frzgpt", "model": f"gsv-v4_lora1min-ep{EP_MAX}-frzgpt",
                              "s1": S1_V3, "s2": s2_1, "datasets": [T]})
                if spk == RTF_SPK: continue
                _, s2_5 = weights_of(spk, "5min", EP_MAX); model = f"gsv-v4_lora5min-ep{EP_MAX}-gptlora-lr{LORA_LR}"
                tests.append({"stage": f"5_{spk}_{r}_test_gptlora", "model": model, "s1": loras[spk], "s2": s2_5, "datasets": [T]})
                if CFG["hard"]:
                    hards.append({"stage": f"5_{spk}_{r}_hard_gptlora", "model": model, "s1": loras[spk], "s2": s2_5,
                                  "datasets": [hard_items(spk, ref)]})
        if CFG["hard"]: shutil.copy2(find_input("hard30.txt"), OUT / "hard30.txt")
        # 第一个任务串行预热（短的测试集任务）；之后长的难句任务先跑，尾部留短任务
        JOBS = tests[:1] + hards + tests[1:]
        print("合成任务数:", len(JOBS), "（测试集", len(tests), "，难例集", len(hards), "）, 句数",
              sum(len(j["datasets"][0]["items"]) for j in JOBS), flush=True)
        if os.environ.get("DRY_RUN"):
            (OUT / "jobs_plan.json").write_text(json.dumps(JOBS, ensure_ascii=False, indent=1), "utf-8"); raise SystemExit("DRY_RUN")
        stage("5_infer_pool", infer_pool, JOBS)
        stage("5f_rtf_serial", rtf_serial, loras)
        stage("6_eval_env", s6_eval_env)
        n_gpu = len(gpus())
        if n_gpu >= 2:
            # GPU 0：嵌入 → Whisper；GPU 1：Paraformer
            def gpu0():
                stage("6e_embeddings", s6e_embeddings, 0); stage("6b_taskbook", s6b_taskbook, 0)
            ths = [threading.Thread(target=gpu0), threading.Thread(target=stage, args=("6c_paraformer", s6c_paraformer, 1))]
        else:
            stage("6e_embeddings", s6e_embeddings, 0)
            ths = [threading.Thread(target=stage, args=(n, f, 0)) for n, f in [("6b_taskbook", s6b_taskbook), ("6c_paraformer", s6c_paraformer)]]
        for t in ths: t.start()
        for t in ths: t.join()
    finally:
        STATUS["total_min"] = round((time.time() - T0) / 60, 1); save_status()
        if not os.environ.get("DRY_RUN"): stage("7_package", s7_package)
        print("=== REPEAT DONE ===", json.dumps(STATUS, ensure_ascii=False, indent=1), flush=True)
