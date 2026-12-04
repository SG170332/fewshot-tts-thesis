"""Build nested 1/5/30-min training subsets + held-out test set for AISHELL-3 SSB0005.
- 5min  = exactly the week-2 subset (59 utts)
- 1min  = prefix of the 5min subset (id order) until >= 60 s
- 30min = 5min + further utts (id order) until >= 1800 s
- refs  = week-2 ref clips 0065/0067/0068 (never trained on)
- test  = last 30 QC-passing utts by id (never trained on)
QC: 1.5 s <= dur <= 12 s, no clipping (peak < 0.999), non-empty hanzi text.
Output: one zip with wavs/, ref_clips/, train_{1,5,30}min.list, test.list, subsets_summary.json
"""
import json, os, sys, zipfile
import numpy as np, soundfile as sf

RAW, W2, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
META = os.environ.get("AISHELL3_META", "aishell3_meta")  # 含 content_train.txt / content_test.txt 的目录
SPK = "SSB0005"
REFS = ["SSB00050065.wav", "SSB00050067.wav", "SSB00050068.wav"]

text = {}
for s in ["train", "test"]:
    for line in open(os.path.join(META, f"content_{s}.txt"), encoding="utf-8"):
        if not line.startswith(SPK): continue
        fn, rest = line.rstrip("\n").split("\t", 1)
        toks = rest.split()
        text[fn] = "".join(toks[0::2]) + "。"

def qc(fn):
    w, sr = sf.read(f"{RAW}/{fn}")
    d = len(w) / sr; peak = float(np.max(np.abs(w)))
    rms = float(np.sqrt(np.mean(w ** 2)))
    return {"dur": d, "peak_dbfs": 20 * np.log10(peak + 1e-9), "rms_dbfs": 20 * np.log10(rms + 1e-9),
            "ok": 1.5 <= d <= 12 and peak < 0.999 and len(text[fn]) > 1}

ids = sorted(text)
Q = {fn: qc(fn) for fn in ids}
w2 = [l.split("|")[0].split("/")[-1] for l in open(f"{W2}/train_5min_colab.list", encoding="utf-8") if l.strip()]
w2_text = {l.split("|")[0].split("/")[-1]: l.strip().split("|")[3] for l in open(f"{W2}/train_5min_colab.list", encoding="utf-8") if l.strip()}
mismatch = [fn for fn in w2 if w2_text[fn] != text[fn]]

ok = [fn for fn in ids if Q[fn]["ok"] and fn not in REFS]
test = [fn for fn in ok if fn not in w2][-30:]
pool = [fn for fn in ok if fn not in w2 and fn not in test]

def take(seq, target, start=()):
    sel, tot = list(start), sum(Q[f]["dur"] for f in start)
    for fn in seq:
        if tot >= target: break
        if fn in sel: continue
        sel.append(fn); tot += Q[fn]["dur"]
    return sel

sub = {"1min": take(w2, 60), "5min": list(w2), "30min": take(pool, 1800, start=w2)}
assert set(sub["1min"]) <= set(sub["5min"]) <= set(sub["30min"])
assert not (set(sub["30min"]) & set(test)) and not (set(sub["30min"]) & set(REFS))

os.makedirs(OUT, exist_ok=True)
zpath = f"{OUT}/aishell3_SSB0005_subsets.zip"
summary = {"speaker": SPK, "source": "AISHELL-3 (Apache-2.0), OpenSLR SLR93", "qc_rule": "1.5s<=dur<=12s, peak<0.999, text non-empty",
           "total_utts": len(ids), "qc_pass": sum(q["ok"] for q in Q.values()), "w2_text_mismatch": mismatch,
           "refs": REFS, "test": {"n": len(test), "sec": round(sum(Q[f]["dur"] for f in test), 1), "ids": test}, "subsets": {}}
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
    used = set(sub["30min"]) | set(test)
    for fn in sorted(used): zf.write(f"{RAW}/{fn}", f"wavs/{fn}")
    for fn in REFS: zf.write(f"{RAW}/{fn}", f"ref_clips/{fn}")
    zf.writestr("ref_clips.txt", "".join(f"{fn}|{text[fn]}\n" for fn in REFS))
    for k, lst in sub.items():
        zf.writestr(f"train_{k}.list", "".join(f"wavs/{fn}|{SPK}|ZH|{text[fn]}\n" for fn in lst))
        summary["subsets"][k] = {"n": len(lst), "sec": round(sum(Q[f]["dur"] for f in lst), 1),
                                  "min": round(sum(Q[f]["dur"] for f in lst) / 60, 2)}
    zf.writestr("test.list", "".join(f"wavs/{fn}|{SPK}|ZH|{text[fn]}\n" for fn in test))
    zf.writestr("subsets_summary.json", json.dumps(summary, ensure_ascii=False, indent=1))
json.dump(summary, open(f"{OUT}/subsets_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in summary.items() if k not in ("test",)}, ensure_ascii=False, indent=1))
print("test:", summary["test"]["n"], "utts", summary["test"]["sec"], "s")
print("zip:", zpath, os.path.getsize(zpath) // 1_000_000, "MB")
