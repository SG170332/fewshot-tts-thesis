"""Speaker similarity (SIM / SECS) for week-2 samples.
Two off-the-shelf speaker-verification models, cosine similarity of embeddings:
  - WavLM-base-plus-sv (microsoft/wavlm-base-plus-sv, x-vector head)
  - ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb)
Comparisons:
  prompt  : synth vs the prompt reference used for inference (SSB00050065)
  heldout : synth vs the two other held-out real clips (0067, 0068), averaged
  real    : real vs real (0065 vs 0067/0068) = same-speaker ceiling
"""
import json, sys, glob, os
import numpy as np, torch, librosa
from transformers import AutoFeatureExtractor, WavLMForXVector
from speechbrain.inference.speaker import EncoderClassifier

root = sys.argv[1]
refs = {k: f"{root}/data/ref_clips/SSB0005{k}.wav" for k in ["0065", "0067", "0068"]}
synth = sorted(glob.glob(f"{root}/results/synth/*.wav"))

def load(p): return librosa.load(p, sr=16000)[0]

fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
wavlm = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").eval()
ecapa = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir="/tmp/sb_ecapa", run_opts={"device": "cpu"})

@torch.no_grad()
def emb(p):
    w = load(p)
    x = fe(w, sampling_rate=16000, return_tensors="pt")
    a = torch.nn.functional.normalize(wavlm(**x).embeddings, dim=-1)[0].numpy()
    b = ecapa.encode_batch(torch.tensor(w)[None]).squeeze().numpy()
    return {"wavlm": a / np.linalg.norm(a), "ecapa": b / np.linalg.norm(b)}

E = {k: emb(p) for k, p in refs.items()}
cos = lambda u, v: float(np.dot(u, v))
rows = []
for p in synth:
    e = emb(p); name = os.path.basename(p)[:-4]
    r = {"sample": name}
    for m in ["wavlm", "ecapa"]:
        r[f"{m}_prompt"] = cos(e[m], E["0065"][m])
        r[f"{m}_heldout"] = np.mean([cos(e[m], E[k][m]) for k in ["0067", "0068"]])
    rows.append(r)
real = {m: np.mean([cos(E["0065"][m], E[k][m]) for k in ["0067", "0068"]]) for m in ["wavlm", "ecapa"]}

def agg(prefix):
    sel = [r for r in rows if r["sample"].startswith(prefix)]
    return {k: round(float(np.mean([r[k] for r in sel])), 4) for k in sel[0] if k != "sample"}

out = {"per_sample": [{k: (round(float(v), 4) if k != "sample" else v) for k, v in r.items()} for r in rows],
       "zero_shot": agg("zero_shot"), "finetuned": agg("finetuned"),
       "real_vs_real": {k: round(float(v), 4) for k, v in real.items()}}
json.dump(out, open(f"{root}/sim_report.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: out[k] for k in ["zero_shot", "finetuned", "real_vs_real"]}, indent=1))
for r in out["per_sample"]: print(r)
