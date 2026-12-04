"""逐句 Paraformer 转写并计算 CER（与 Colab 实验内的 Paraformer 阶段代码相同，可在本地 CPU 运行）。
第二轮实验的 Paraformer 阶段在 Colab 上卡住，experiments/w03_data_amount/results/round2_ssb0005/eval/paraformer_metrics.json 由本脚本在本地重算。

模型：FunASR 的 `paraformer-zh` 别名在 ModelScope 上指向 SeACo-Paraformer large。
ModelScope 下载慢时可用 HF 镜像 JunHowie/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch，
下载后用 PARA_MODEL=<本地目录> 指定；已核对与 Colab 结果逐句一致。
注意 HF 上的 funasr/paraformer-zh 是不带 SeACo 的普通 Paraformer，结果会不同。

用法：PARA_MODEL=<模型目录或 paraformer-zh> python experiments/w03_data_amount/analysis/paraformer_eval.py <含 MODEL_*.jsonl 与音频的 eval 目录>
"""
import glob, json, os, re, sys
from funasr import AutoModel
EVAL = sys.argv[1]
asr = AutoModel(model=os.environ.get("PARA_MODEL", "paraformer-zh"), disable_update=True)
clean = lambda s: re.sub(r"[\s，。！？、；：“”\"'（）()《》.,!?…—·-]", "", s)
def lev(a, b):
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]; dp[j] = prev if a[i-1] == b[j-1] else 1 + min(prev, dp[j], dp[j-1]); prev = cur
    return dp[len(b)]
out = {}
for m in sorted(p for p in glob.glob(f"{EVAL}/MODEL_*.jsonl") if not p.endswith("_wavlm_seed_tts.jsonl")):
    rows = [json.loads(l) for l in open(m, encoding="utf-8") if l.strip()]
    errs = chars = 0; res = []
    for r in rows:
        hyp = asr.generate(input=os.path.join(EVAL, r["audio_filepath"]))[0]["text"].replace(" ", "")
        a, b = clean(r["text"]), clean(hyp); e = lev(a, b); errs += e; chars += len(a)
        res.append({"id": r.get("id"), "paraformer": hyp, "cer": round(e / max(len(a), 1), 4)})
    out[os.path.basename(m)] = {"cer_paraformer_micro": round(errs / max(chars, 1), 4), "rows": res}
    print(os.path.basename(m), out[os.path.basename(m)]["cer_paraformer_micro"], flush=True)
json.dump(out, open(f"{EVAL}/paraformer_metrics.json", "w"), ensure_ascii=False, indent=1)
