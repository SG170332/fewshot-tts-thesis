# Kaggle T4×2 入口：把数据集里的输入链接到 /content（与 Colab 相同的目录结构），原样运行 run_ref_sensitivity.py，
# 再把结果复制到 /kaggle/working/outputs 供下载。Kaggle 会自动解压数据集中的 zip，主脚本同时支持 zip 与已解压目录。
import glob, os, shutil, subprocess, sys, time
from pathlib import Path

t0 = time.time()
INP = Path("/kaggle/input")
NEED = ["run_ref_sensitivity.py", "speaker_embedders.py", "pretrained_eres2netv2.ckpt", "hard30.txt", "ref_config.json",
        "w4_refs_pack.zip", "weights_week3b.zip", "weights_week3c.zip",
        "aishell3_SSB0005_subsets.zip", "aishell3_SSB0609_subsets.zip", "aishell3_SSB0149_subsets.zip"]
OPTIONAL = {"ref_config.json"}

try:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout, flush=True)
except FileNotFoundError:
    print("（没有 nvidia-smi）", flush=True)
print("CPU:", os.cpu_count(), "RAM(GB):", round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1), flush=True)

def locate(name):
    """在 /kaggle/input 下找文件本身；zip 被解压时找同名（去 .zip）目录。"""
    hits = [Path(p) for p in glob.glob(str(INP / "**" / name), recursive=True)]
    if hits: return hits[0]
    if name.endswith(".zip"):
        stem = name[:-4]
        dirs = [Path(p) for p in glob.glob(str(INP / "**" / stem), recursive=True) if os.path.isdir(p)]
        if dirs: return dirs[0]
    return None

Path("/content").mkdir(exist_ok=True)
for n in NEED:
    src = locate(n)
    if src is None:
        if n in OPTIONAL: continue
        sys.exit(f"数据集中缺少 {n}")
    dst = Path("/content") / (n if src.name == n else src.name)
    if dst.exists() or dst.is_symlink(): dst.unlink() if not dst.is_dir() or dst.is_symlink() else shutil.rmtree(dst)
    os.symlink(src, dst)
    print("input:", n, "->", src, flush=True)

rc = subprocess.run([sys.executable, "/content/run_ref_sensitivity.py"], cwd="/content").returncode
print("EXIT", rc, "elapsed", round((time.time() - t0) / 60, 1), "min", flush=True)

OUT = Path("/kaggle/working/outputs"); OUT.mkdir(parents=True, exist_ok=True)
for f in ["stage_status.json", "run_refs.log", "results_refs.zip"]:
    p = Path("/content/outputs") / f
    if p.exists(): shutil.copy2(p, OUT / f)
print(sorted(x.name for x in OUT.iterdir()), flush=True)
sys.exit(rc)
