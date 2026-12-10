"""把一轮运行脚本嵌进 kaggle_wrapper.py，推送到 Kaggle（GPU T4×2），并按排队规则盯到开始运行。

用法：python push_kernel.py <运行脚本> <kernel 名> [--dataset 用户名/thesis-w4-refs-data] [--log run_x.log] [--zip results_x.zip]
     python push_kernel.py ... --watch-only     只盯已提交的任务

排队规则：提交后每 5 分钟查一次状态，还在 QUEUED 就删掉 kernel 重新提交，直到进入 RUNNING。
需要 kaggle CLI 已登录（KAGGLE_API_TOKEN 或 ~/.kaggle/access_token）。
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("script"); ap.add_argument("kernel")
ap.add_argument("--dataset", default="sdgc233/thesis-w4-refs-data")
ap.add_argument("--log", default=None); ap.add_argument("--zip", default=None)
ap.add_argument("--interval", type=int, default=300); ap.add_argument("--max-resubmit", type=int, default=30)
ap.add_argument("--watch-only", action="store_true")
ap.add_argument("--extra", action="append", default=[], help="一并写到 /content 的源文件，可重复")
a = ap.parse_args()

user = a.dataset.split("/")[0]; slug = f"{user}/{a.kernel}"
script = Path(a.script).resolve()
stem = script.stem.replace("run_", "")
log = a.log or f"run_{stem}.log"; zp = a.zip or f"results_{stem}.zip"

def kaggle(*args, check=True):
    p = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    if check and p.returncode != 0: raise RuntimeError(f"kaggle {' '.join(args)}: {p.stdout}{p.stderr}")
    return (p.stdout + p.stderr).strip()

def build():
    src = (HERE / "kaggle_wrapper.py").read_text("utf-8")
    src = (src.replace('"__RUN_NAME__"', json.dumps(script.name))
              .replace('"__RUN_SRC__"', json.dumps(script.read_text("utf-8"), ensure_ascii=False))
              .replace('"__EXTRA__"', json.dumps({Path(f).name: Path(f).read_text("utf-8") for f in a.extra}, ensure_ascii=False))
              .replace('"__LOG__"', json.dumps(log)).replace('"__ZIP__"', json.dumps(zp)))
    d = HERE / "_kaggle_kernel" / a.kernel; d.mkdir(parents=True, exist_ok=True)
    (d / "kernel.py").write_text(src, "utf-8")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": slug, "title": a.kernel, "code_file": "kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [a.dataset], "competition_sources": [], "kernel_sources": []}, indent=1), "utf-8")
    return d

def status():
    s = kaggle("kernels", "status", slug, check=False)
    return s.split('"')[-2] if '"' in s else s

def push():
    print(time.strftime("%H:%M:%S"), "push", slug, flush=True)
    print(kaggle("kernels", "push", "-p", str(build())), flush=True)

if not a.watch_only: push()
n = 0
while True:
    time.sleep(a.interval)
    s = status(); print(time.strftime("%H:%M:%S"), s, flush=True)
    if "RUNNING" in s.upper(): print("RUNNING", flush=True); break
    if any(x in s.upper() for x in ("COMPLETE", "ERROR", "CANCEL")): print("ENDED", s, flush=True); break
    if "QUEUED" in s.upper():
        n += 1
        if n > a.max_resubmit: sys.exit("排队重提次数超过上限")
        print(f"仍在排队，删除后重新提交（第 {n} 次）", flush=True)
        print(kaggle("kernels", "delete", slug, "-y", check=False), flush=True)
        time.sleep(10); push()
