# Kaggle 补跑：任务书口径的 Whisper large-v3 字错率与 SpeechBrain ECAPA SECS。
# 冻结 GPT、GPT LoRA 两次运行的这一步因 CUDA 12 运行库路径出错而跳过；补齐实验（thesis-w4-repeat）的这一步因缺 zhconv 失败。这里补上。
# 输入：两个任务的输出（kernel_sources 挂载）。评测代码 TASKBOOK_CODE 与 LB_COMMIT 从运行脚本里读取（推送时由 push_kernel.py 嵌入 MAIN_SRC），
# 与主流程完全一致。修正：nvidia.cublas.lib 是命名空间包，运行库目录从 __path__ 取。
import ast, glob, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path

MAIN_SRC = "__MAIN_SRC__"          # 由 push_kernel.py 替换为 round1_freeze_gpt/run_freeze_gpt.py 的源码
# 第 1 次（thesis-w4-taskbook2 v1）：frzgpt、gptlora；第 2 次（v2）：repeat（该次运行评测环境缺 zhconv，这一步失败）
RUNS = {"repeat": "results_repeat.zip"}

t0 = time.time()
INP, WORK, OUT = Path("/kaggle/input"), Path("/content"), Path("/kaggle/working/outputs")
WORK.mkdir(exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)


def sh(cmd):
    print("$", cmd, flush=True); subprocess.run(cmd, shell=True, check=True)


consts = {}
for node in ast.walk(ast.parse(MAIN_SRC)):
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in ("TASKBOOK_CODE", "LB_COMMIT") and isinstance(node.value, ast.Constant):
                consts[t.id] = node.value.value
TASKBOOK_CODE, LB_COMMIT = consts["TASKBOOK_CODE"], consts["LB_COMMIT"]

sh("pip install -q faster-whisper speechbrain kaldialign regex zhconv soundfile librosa nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*'")
sh(f"cd {WORK} && ( [ -d open-tts-leaderboard ] || git clone -q https://github.com/huggingface/open-tts-leaderboard.git ) "
   f"&& cd open-tts-leaderboard && git checkout -q {LB_COMMIT}")

PROBE = ("import numpy as np; from faster_whisper import WhisperModel; m=WhisperModel('tiny', device='cuda', compute_type='float16');"
         "list(m.transcribe(np.zeros(16000, np.float32), language='zh')[0]); print('GPU OK')")
env = None
for use_pip in (True, False):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    if use_pip:
        p = subprocess.run([sys.executable, "-c", "import nvidia.cublas.lib as a,nvidia.cudnn.lib as b;"
                            "print(list(a.__path__)[0]+':'+list(b.__path__)[0])"], capture_output=True, text=True)
        if p.returncode != 0 or not p.stdout.strip(): continue
        e["LD_LIBRARY_PATH"] = p.stdout.strip() + ":" + e.get("LD_LIBRARY_PATH", "")
    q = subprocess.run([sys.executable, "-c", PROBE], env=e, capture_output=True, text=True)
    print(f"probe pip_libs={use_pip}:", q.stdout.strip(), q.stderr.strip()[-800:], flush=True)
    if q.returncode == 0 and "GPU OK" in q.stdout: env = e; break
if env is None: sys.exit("faster-whisper 无法使用 GPU，停止（CPU 跑会超时）")

(WORK / "taskbook_eval.py").write_text(TASKBOOK_CODE, "utf-8")
rc_all = 0
for tag, zname in RUNS.items():
    EVAL = WORK / f"eval_{tag}"
    zips = glob.glob(str(INP / "**" / zname), recursive=True)
    if zips:
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(WORK / f"x_{tag}", [n for n in z.namelist() if n.startswith("eval/")])
        shutil.move(str(WORK / f"x_{tag}" / "eval"), str(EVAL))
    else:
        cand = [Path(p) for p in glob.glob(str(INP / "**" / "eval"), recursive=True)
                if os.path.isdir(p) and tag in p and glob.glob(os.path.join(p, "MODEL_*.jsonl"))]
        if not cand: print("缺少", zname, flush=True); rc_all = 1; continue
        shutil.copytree(cand[0], EVAL)
    print(tag, "manifests:", len(glob.glob(str(EVAL / "MODEL_*.jsonl"))), flush=True)
    rc = subprocess.run([sys.executable, str(WORK / "taskbook_eval.py"), str(EVAL)], env=env).returncode
    if (EVAL / "taskbook_metrics.json").exists(): shutil.copy(EVAL / "taskbook_metrics.json", OUT / f"taskbook_metrics_{tag}.json")
    rc_all |= rc
print("EXIT", rc_all, "elapsed", round((time.time() - t0) / 60, 1), "min", flush=True)
sys.exit(rc_all)
