"""生成 GPU 运行包 w4_refs_kit/（不含 3 个说话人数据包与 2 个权重包，它们从 Google Drive 下载后放进运行包目录）。

用法：python build_kit.py <输出目录> --raw SSB0005=<wav 目录> --raw SSB0609=<AISHELL-3 根目录> --raw SSB0149=<AISHELL-3 根目录> [--meta 标注目录]
  参考音频按 data/aishell3/splits/<说话人>/refs_w4.txt 从原始数据复制；若要重新抽取，先运行 python -m fewshot_tts.data.refs。
"""
import argparse, glob, os, shutil, zipfile

from fewshot_tts.speaker import ensure_eres2netv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--raw", action="append", required=True)
ap.add_argument("--hard30", default=None, help="hard30.txt；默认用 python -m fewshot_tts.data.seedtts 的输出")
a = ap.parse_args()
raw = dict(x.split("=", 1) for x in a.raw)
kit = os.path.join(a.out, "w4_refs_kit"); os.makedirs(os.path.join(kit, "kaggle"), exist_ok=True)

shutil.copy2(os.path.join(HERE, "colab", "round1_refs", "run_ref_sensitivity.py"), kit)
shutil.copy2(os.path.join(HERE, "colab", "round1_refs", "run_ref_colab.sh"), kit)
shutil.copy2(os.path.join(ROOT, "src", "fewshot_tts", "speaker.py"), os.path.join(kit, "speaker_embedders.py"))
for f in ["kaggle_wrapper.py", "run_ref_kaggle.sh"]:
    shutil.copy2(os.path.join(HERE, "kaggle", f), os.path.join(kit, "kaggle", f))
ensure_eres2netv2(os.path.join(kit, "pretrained_eres2netv2.ckpt"))
if a.hard30: shutil.copy2(a.hard30, os.path.join(kit, "hard30.txt"))

with zipfile.ZipFile(os.path.join(kit, "w4_refs_pack.zip"), "w", zipfile.ZIP_DEFLATED) as zf:
    for spk, root in raw.items():
        sd = os.path.join(ROOT, "data", "aishell3", "splits", spk)
        files = {os.path.basename(p): p for p in glob.glob(f"{root}/*/wav/{spk}/*.wav") + glob.glob(f"{root}/{spk}*.wav")}
        for l in open(os.path.join(sd, "refs_w4.txt"), encoding="utf-8"):
            if l.strip(): zf.write(files[l.split("|")[1]], f"{spk}/{l.split('|')[1]}")
        zf.write(os.path.join(sd, "refs_w4.txt"), f"{spk}/refs.txt"); zf.write(os.path.join(sd, "refs_w4.json"), f"{spk}/refs.json")
print("kit ->", kit, sorted(os.listdir(kit)))
