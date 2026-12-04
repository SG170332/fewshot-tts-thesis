"""AISHELL-3 单说话人数据划分：嵌套的 1/5/30 分钟训练子集、参考音频与测试集。

规则（按句子 ID 排序后确定，不含随机性）：
  - 质检：1.5 s <= 时长 <= 12 s，峰值 < 0.999（无削波），文本非空
  - 参考音频：质检通过、时长 4~7 s 的前 3 句，不参与训练和测试
  - 测试集：其余句子中 ID 最大的若干句，最多 50 句，且保证剩余句子仍够 30 分钟
  - 训练子集：剩余句子按 ID 顺序累加到 >= 60 / 300 / 1800 s，三者天然嵌套
输出 aishell3_<说话人>_subsets.zip：wavs/、ref_clips/、ref_clips.txt、train_{1,5,30}min.list、test.list、subsets_summary.json，
列表格式与 GPT-SoVITS 训练列表相同：wavs/<文件名>|<说话人>|ZH|<文本>

命令行：python -m fewshot_tts.data.aishell3 <AISHELL-3 根目录> <说话人> <输出目录> [--meta <标注目录>]
  AISHELL-3 根目录下为 train/wav/<说话人>/ 与 test/wav/<说话人>/；标注目录含 content_train.txt 与 content_test.txt
"""
import argparse, glob, json, os, zipfile

import numpy as np
import soundfile as sf

SOURCE = "AISHELL-3 (Apache-2.0), OpenSLR SLR93; full mirror shenyunhang/AISHELL-3"
QC_RULE = "1.5s<=dur<=12s, peak<0.999, text non-empty"
TARGETS = {"1min": 60, "5min": 300, "30min": 1800}


def read_text(meta_dir, spk):
    """读 AISHELL-3 标注：去掉拼音，只保留汉字，句末补句号。"""
    text = {}
    for s in ["train", "test"]:
        for line in open(os.path.join(meta_dir, f"content_{s}.txt"), encoding="utf-8"):
            if not line.startswith(spk):
                continue
            fn, rest = line.rstrip("\n").split("\t", 1)
            text[fn] = "".join(rest.split()[0::2]) + "。"
    return text


def qc(path, text):
    w, sr = sf.read(path); d = len(w) / sr; peak = float(np.max(np.abs(w)))
    return {"dur": d, "sr": sr, "ok": 1.5 <= d <= 12 and peak < 0.999 and len(text) > 1}


def build_subsets(raw_root, spk, out_dir, meta_dir, test_max=50):
    need = TARGETS["30min"]
    text = read_text(meta_dir, spk)
    path = {os.path.basename(p): p for p in glob.glob(f"{raw_root}/*/wav/{spk}/*.wav")}
    ids = sorted(fn for fn in text if fn in path)
    Q = {fn: qc(path[fn], text[fn]) for fn in ids}
    ok = [fn for fn in ids if Q[fn]["ok"]]
    refs = [fn for fn in ok if 4 <= Q[fn]["dur"] <= 7][:3]
    rest = [fn for fn in ok if fn not in refs]

    test = []
    while len(test) < test_max:
        pool = rest[:-(len(test) + 1)]
        if sum(Q[f]["dur"] for f in pool) < need + 5:
            break
        test = rest[-(len(test) + 1):]
    pool = rest[:len(rest) - len(test)]

    def prefix(target):
        sel, tot = [], 0.0
        for fn in pool:
            if tot >= target:
                break
            sel.append(fn); tot += Q[fn]["dur"]
        return sel

    sub = {k: prefix(t) for k, t in TARGETS.items()}
    assert sum(Q[f]["dur"] for f in sub["30min"]) >= need
    assert not (set(sub["30min"]) & set(test)) and not (set(sub["30min"]) & set(refs))

    os.makedirs(out_dir, exist_ok=True)
    zpath = f"{out_dir}/aishell3_{spk}_subsets.zip"
    summary = {"speaker": spk, "source": SOURCE, "qc_rule": QC_RULE, "total_utts": len(ids),
               "total_min": round(sum(q["dur"] for q in Q.values()) / 60, 2), "qc_pass": len(ok),
               "sample_rates": sorted({q["sr"] for q in Q.values()}), "refs": refs,
               "test": {"n": len(test), "sec": round(sum(Q[f]["dur"] for f in test), 1),
                        "chars": sum(len(text[f]) - 1 for f in test), "ids": test}, "subsets": {}}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in sorted(set(sub["30min"]) | set(test)):
            zf.write(path[fn], f"wavs/{fn}")
        for fn in refs:
            zf.write(path[fn], f"ref_clips/{fn}")
        zf.writestr("ref_clips.txt", "".join(f"{fn}|{text[fn]}\n" for fn in refs))
        for k, lst in sub.items():
            zf.writestr(f"train_{k}.list", "".join(f"wavs/{fn}|{spk}|ZH|{text[fn]}\n" for fn in lst))
            summary["subsets"][k] = {"n": len(lst), "sec": round(sum(Q[f]["dur"] for f in lst), 1)}
        zf.writestr("test.list", "".join(f"wavs/{fn}|{spk}|ZH|{text[fn]}\n" for fn in test))
        zf.writestr("subsets_summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
    json.dump(summary, open(f"{out_dir}/subsets_summary_{spk}.json", "w"), ensure_ascii=False, indent=1)
    return zpath, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("raw_root"); ap.add_argument("speaker"); ap.add_argument("out_dir")
    ap.add_argument("--meta", default=os.environ.get("AISHELL3_META", "aishell3_meta"))
    a = ap.parse_args()
    zpath, s = build_subsets(a.raw_root, a.speaker, a.out_dir, a.meta)
    print(a.speaker, {k: v for k, v in s.items() if k not in ("test", "source", "qc_rule")})
    print("  test:", s["test"]["n"], "utts,", s["test"]["sec"], "s,", s["test"]["chars"], "chars")
    print("  zip:", zpath, os.path.getsize(zpath) // 1_000_000, "MB")


if __name__ == "__main__":
    main()
