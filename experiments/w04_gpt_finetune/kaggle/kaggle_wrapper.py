# Kaggle T4×2 入口（第四周 GPT 微调方式实验）。
# 输入沿用参考音频实验的数据集 <用户名>/thesis-w4-refs-data（数据、参考音频、第三周权重、评测模型），不重新上传。
# Kaggle 脚本任务只能上传一个代码文件，所以 push_kernel.py 推送前把本轮的运行脚本以字符串形式写进 RUN_SRC。
# 流程：把数据集里的输入链接到 /content（与 Colab 相同的目录结构）→ 写出并运行运行脚本 → 把结果复制到 /kaggle/working/outputs。
import glob, os, shutil, subprocess, sys, time
from pathlib import Path

RUN_NAME = "__RUN_NAME__"          # 由 push_kernel.py 替换
RUN_SRC = "__RUN_SRC__"            # 由 push_kernel.py 替换
EXTRA = "__EXTRA__"                # 运行脚本要用到的其他源文件 {文件名: 内容}，由 push_kernel.py 替换
OUTPUTS = ["stage_status.json", "__LOG__", "__ZIP__"]

t0 = time.time()
INP = Path("/kaggle/input")
NEED = ["speaker_embedders.py", "pretrained_eres2netv2.ckpt", "hard30.txt", "ref_config.json",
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

for name, src in (EXTRA or {}).items(): (Path("/content") / name).write_text(src, "utf-8")
run = Path("/content") / RUN_NAME
run.write_text(RUN_SRC, "utf-8")
rc = subprocess.run([sys.executable, str(run)], cwd="/content").returncode
print("EXIT", rc, "elapsed", round((time.time() - t0) / 60, 1), "min", flush=True)

OUT = Path("/kaggle/working/outputs"); OUT.mkdir(parents=True, exist_ok=True)
for f in OUTPUTS:
    p = Path("/content/outputs") / f
    if p.exists(): shutil.copy2(p, OUT / f)
print(sorted(x.name for x in OUT.iterdir()), flush=True)
sys.exit(rc)
