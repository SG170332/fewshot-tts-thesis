"""Seed-TTS-eval 中文测试集的固定种子抽样。

  zh_meta_200.lst：常规集 meta.lst（2020 句）抽 200 句
  zh_hard_100.lst：难例集 hardcase.lst（400 句）抽 100 句
  hard30.txt     ：zh_hard_100.lst 的前 30 句，格式 `id|文本`
规则：sorted(random.Random(1234).sample(range(N), n))，保持原文件顺序；抽出的句子 ID 见 data/seedtts/*.ids。

命令行：python -m fewshot_tts.data.seedtts <seed-tts-eval>/seedtts_testset/zh <输出目录>
  输出目录另含 prompt-wavs/（被抽中句子的参考音频）。
"""
import argparse, os, random, shutil

SEED = 1234


def sample(src_dir, lst, n, seed=SEED):
    lines = [l for l in open(os.path.join(src_dir, lst), encoding="utf-8").read().splitlines() if l.strip()]
    idx = sorted(random.Random(seed).sample(range(len(lines)), n))
    return [lines[i] for i in idx]


def build(src_dir, out_dir):
    os.makedirs(os.path.join(out_dir, "prompt-wavs"), exist_ok=True)
    meta, hard = sample(src_dir, "meta.lst", 200), sample(src_dir, "hardcase.lst", 100)
    for name, sel in [("zh_meta_200.lst", meta), ("zh_hard_100.lst", hard)]:
        open(os.path.join(out_dir, name), "w", encoding="utf-8").write("\n".join(sel) + "\n")
        for l in sel:
            wav = l.split("|")[2]
            shutil.copy2(os.path.join(src_dir, wav), os.path.join(out_dir, "prompt-wavs", os.path.basename(wav)))
    with open(os.path.join(out_dir, "hard30.txt"), "w", encoding="utf-8") as f:
        for l in hard[:30]:
            p = l.split("|"); f.write(f"{p[0]}|{p[3]}\n")
    return meta, hard


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src_dir"); ap.add_argument("out_dir")
    a = ap.parse_args()
    meta, hard = build(a.src_dir, a.out_dir)
    print("meta", len(meta), "hard", len(hard), "hard30", 30, "->", a.out_dir)


if __name__ == "__main__":
    main()
