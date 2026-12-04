# Kaggle wrapper for the week-2 reproduction kit.
# Keeps run_week2_reproduce.py unchanged: it expects /content/... paths (Colab layout),
# so we recreate that layout on Kaggle, run it, then copy outputs to /kaggle/working.
import os, shutil, subprocess, sys, zipfile, glob, time
from pathlib import Path

t0 = time.time()
INP = Path("/kaggle/input")
print("input tree:", flush=True)
for r, d, f in os.walk(INP):
    if r.count("/") <= 5:
        print(" ", r, f[:6], flush=True)

Path("/content").mkdir(exist_ok=True)

# 1) dataset zip -> /content/aishell3_SSB0005_5min.zip (Kaggle may have auto-extracted it)
dst_zip = Path("/content/aishell3_SSB0005_5min.zip")
zips = [Path(p) for p in glob.glob(str(INP / "**/aishell3_SSB0005_5min.zip"), recursive=True) if Path(p).is_file()]
if zips:
    shutil.copy2(zips[0], dst_zip)
else:
    lists = glob.glob(str(INP / "**/train_5min_colab.list"), recursive=True)
    assert lists, "dataset not found"
    root = Path(lists[0]).parent
    with zipfile.ZipFile(dst_zip, "w") as zf:
        for p in root.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(root))
print("dataset zip ready:", dst_zip.stat().st_size, flush=True)

# 2) the unchanged reproduction script
scripts = glob.glob(str(INP / "**/run_week2_reproduce.py"), recursive=True)
assert scripts, "run_week2_reproduce.py not found"
shutil.copy2(scripts[0], "/content/run_week2_reproduce.py")

# 3) run it (same as `colab exec -f run_week2_reproduce.py`)
rc = subprocess.run([sys.executable, "/content/run_week2_reproduce.py"], cwd="/content").returncode
print("REPRO EXIT", rc, "elapsed", round(time.time() - t0), "s", flush=True)

# 4) collect outputs
OUT = Path("/kaggle/working/outputs"); OUT.mkdir(parents=True, exist_ok=True)
for p in ["/content/outputs/results_bundle.zip", "/content/outputs/weights_bundle.zip",
          "/content/outputs/experiment_report.json", "/content/outputs/train_metrics.json",
          "/content/outputs/gpu_info.txt"]:
    if os.path.exists(p):
        shutil.copy2(p, OUT / os.path.basename(p))
print(sorted(x.name for x in OUT.iterdir()), flush=True)
if rc != 0:
    sys.exit(rc)
