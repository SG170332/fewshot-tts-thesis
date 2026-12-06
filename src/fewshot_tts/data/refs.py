"""参考音频的随机抽取（第四周起使用）。

做法与主流零样本 TTS 评测一致：参考取自同一说话人的另一句话，随机抽取，多条参考的结果取平均。
  候选池：同一说话人、不在训练集（30 分钟全集，已包含 1/5 分钟子集）与测试集中、
          质检通过（峰值 < 0.999、文本非空）、时长 3~10 s（GPT-SoVITS 对参考音频的硬限制）的录音，
          并排除第三周所用的参考（另记为 r0，只用于检验复现）。
  抽取：候选池按句子 ID 排序后 random.Random(1234).sample(候选池, 3)，依次记为 r1、r2、r3。
另为每条参考记录描述指标：时长、峰值与 RMS 电平（dBFS）、估计信噪比
（25 ms 帧能量的 95% 分位与 10% 分位之差，dB），供分析参考质量与结果的关系。

命令行：python -m fewshot_tts.data.refs <说话人 wav 目录或 AISHELL-3 根目录> <说话人> <划分目录> <输出目录> [--meta 标注目录]
  划分目录为 data/aishell3/splits/<说话人>/（需含 train_30min.list、test.list、ref_clips.txt）
输出：<输出目录>/<说话人>/ 下的参考音频、refs.txt（标签|文件名|文本）与 refs.json（含描述指标与候选池大小）
"""
import argparse, glob, json, os, random, shutil

import numpy as np
import soundfile as sf

from fewshot_tts.data.aishell3 import read_text

SEED, K, DUR = 1234, 3, (3.0, 10.0)


def descriptors(path):
    w, sr = sf.read(path, dtype="float32")
    if w.ndim > 1: w = w[:, 0]
    n = int(0.025 * sr); fr = w[: len(w) // n * n].reshape(-1, n)
    e = 10 * np.log10(np.mean(fr ** 2, 1) + 1e-12)
    return {"duration": round(len(w) / sr, 2), "peak_dbfs": round(float(20 * np.log10(np.max(np.abs(w)) + 1e-12)), 1),
            "rms_dbfs": round(float(10 * np.log10(np.mean(w ** 2) + 1e-12)), 1),
            "snr_est_db": round(float(np.percentile(e, 95) - np.percentile(e, 10)), 1)}


def list_ids(path):
    return {l.split("|")[0].split("/")[-1] for l in open(path, encoding="utf-8") if l.strip()}


def select_refs(raw, spk, split_dir, meta_dir, k=K, seed=SEED):
    text = read_text(meta_dir, spk)
    files = glob.glob(f"{raw}/*/wav/{spk}/*.wav") or glob.glob(f"{raw}/{spk}*.wav")
    path = {os.path.basename(p): p for p in files}
    used = list_ids(os.path.join(split_dir, "train_30min.list")) | list_ids(os.path.join(split_dir, "test.list"))
    r0 = open(os.path.join(split_dir, "ref_clips.txt"), encoding="utf-8").readline().split("|")[0]
    pool = []
    for fn in sorted(path):
        if fn in used or fn == r0 or fn not in text or len(text[fn]) <= 1: continue
        info = sf.info(path[fn])
        if not (DUR[0] <= info.duration <= DUR[1]): continue
        w, _ = sf.read(path[fn], dtype="float32")
        if np.max(np.abs(w)) >= 0.999: continue
        pool.append(fn)
    picked = random.Random(seed).sample(pool, k)
    refs = [{"tag": "r0", "file": r0, "text": text[r0], "source": "第三周所用参考，仅用于检验复现"}]
    refs += [{"tag": f"r{i}", "file": fn, "text": text[fn], "source": "随机抽取"} for i, fn in enumerate(picked, 1)]
    for r in refs:
        r.update(descriptors(path[r["file"]]))
    return refs, pool, path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw"); ap.add_argument("speaker"); ap.add_argument("split_dir"); ap.add_argument("out_dir")
    ap.add_argument("--meta", default=os.environ.get("AISHELL3_META", "aishell3_meta"))
    a = ap.parse_args()
    refs, pool, path = select_refs(a.raw, a.speaker, a.split_dir, a.meta)
    d = os.path.join(a.out_dir, a.speaker); os.makedirs(d, exist_ok=True)
    for r in refs:
        shutil.copy2(path[r["file"]], os.path.join(d, r["file"]))
    open(os.path.join(d, "refs.txt"), "w", encoding="utf-8").write("".join(f"{r['tag']}|{r['file']}|{r['text']}\n" for r in refs))
    json.dump({"speaker": a.speaker, "seed": SEED, "k": K, "duration_range_s": DUR, "pool_size": len(pool), "refs": refs},
              open(os.path.join(d, "refs.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(a.speaker, "pool", len(pool), [(r["tag"], r["file"], r["duration"], r["snr_est_db"]) for r in refs])


if __name__ == "__main__":
    main()
