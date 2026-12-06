"""相似度模型的区分能力检验：在 AISHELL-3 的 24 名说话人（12 女 12 男，不含本课题 3 人）上比较三个说话人嵌入模型。

每人 12 句（2~10 s），全部两两配对：同一说话人 1584 对，不同说话人 39744 对，其中同性别 19008 对。
指标：EER（等错误率，越低越好）与 AUC；另报同性别条件下的 EER，排除"按性别就能分开"的容易情况，
更接近 TTS 评测中合成语音与目标说话人比较的场景。说话人与句子清单见 sv_trials_spec.json，可复现。

用法：python speaker_model_check.py <数据目录> [--device cpu]
  数据目录不存在的文件会从 Hugging Face 镜像 shenyunhang/AISHELL-3 下载。
  需要 OPEN_TTS_LEADERBOARD、SPEAKERLAB（3D-Speaker 源码）与 ERES2NETV2_CKPT 三个环境变量。
输出：../results/speaker_model_check.json
"""
import argparse, itertools, json, os

import numpy as np

from fewshot_tts.speaker import load_models

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("data_dir"); ap.add_argument("--device", default="cpu")
a = ap.parse_args()
spec = json.load(open(os.path.join(HERE, "sv_trials_spec.json"), encoding="utf-8"))
items = [(s, f) for s in spec["speakers"] for f in spec["files"][s]]
for _, f in items:
    if not os.path.exists(os.path.join(a.data_dir, f)):
        from huggingface_hub import hf_hub_download
        hf_hub_download("shenyunhang/AISHELL-3", f, repo_type="dataset", local_dir=a.data_dir)

M = load_models(os.environ["OPEN_TTS_LEADERBOARD"], os.environ["SPEAKERLAB"], os.environ["ERES2NETV2_CKPT"], a.device)
spk = [s for s, _ in items]; sex = [spec["gender"][s] for s in spk]
pairs = list(itertools.combinations(range(len(items)), 2))


def eer(same, diff):
    ths = np.unique(np.concatenate([same, diff]))
    frr = np.searchsorted(np.sort(same), ths, side="left") / len(same)        # 同人被拒
    far = 1 - np.searchsorted(np.sort(diff), ths, side="left") / len(diff)    # 异人被接受
    i = np.argmin(np.abs(frr - far)); return float((frr[i] + far[i]) / 2)


out = {"n_speakers": len(spec["speakers"]), "n_utts": len(items), "models": {}}
for name, m in M.items():
    E = np.stack([m.embed(os.path.join(a.data_dir, f)) for _, f in items]); S = E @ E.T
    same = np.array([S[i, j] for i, j in pairs if spk[i] == spk[j]])
    diff = np.array([S[i, j] for i, j in pairs if spk[i] != spk[j]])
    diff_sg = np.array([S[i, j] for i, j in pairs if spk[i] != spk[j] and sex[i] == sex[j]])
    auc = float((same[:, None] > diff[None, :]).mean())
    r = {"eer": round(eer(same, diff) * 100, 2), "eer_same_gender": round(eer(same, diff_sg) * 100, 2), "auc": round(auc, 4),
         "same_mean": round(float(same.mean()), 3), "diff_mean": round(float(diff.mean()), 3),
         "n_same": len(same), "n_diff": len(diff), "n_diff_same_gender": len(diff_sg)}
    out["models"][name] = r; print(name, r, flush=True)
os.makedirs(os.path.join(HERE, "..", "results"), exist_ok=True)
json.dump(out, open(os.path.join(HERE, "..", "results", "speaker_model_check.json"), "w"), ensure_ascii=False, indent=1)
