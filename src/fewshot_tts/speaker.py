"""说话人嵌入：本课题评测音色相似度所用的三个模型，统一为 embed(音频路径) -> 单位向量。

  wavlm   WavLM-Large + ECAPA-TDNN 头（microsoft/UniSpeech wavlm_large_finetune.pth），即 Seed-TTS-eval 的 SIM 模型。
          直接复用 open-tts-leaderboard（commit 2cc0ea1）的实现，权重按其 SHA256 校验。主指标，与文献和第三周可比。
  eres2netv2  3D-Speaker ERes2NetV2，在 20 万中文说话人上训练（ModelScope iic/speech_eres2netv2_sv_zh-cn_16k-common）。
          中文领域的第二意见；CosyVoice 系列以 ERes2Net 报告说话人相似度。
  ecapa   SpeechBrain ECAPA-TDNN（speechbrain/spkrec-ecapa-voxceleb），任务书指定的 SECS。

预处理与各自原始实现一致：WavLM 用 transformers 的 load_audio 重采样到 16 kHz、截断 30 s；
ERes2NetV2 读入后用 torchaudio 重采样，80 维 Kaldi fbank、减均值；ECAPA 用 librosa 读入 16 kHz。
依赖：open-tts-leaderboard 与 3D-Speaker（commit 065629c）的源码目录、ERes2NetV2 权重文件。

本文件同时作为 GPU 运行包中的 speaker_embedders.py 使用，修改后需重新生成运行包。
"""
import hashlib, os, sys

import numpy as np

ERES2NETV2_URL = ("https://www.modelscope.cn/api/v1/models/iic/speech_eres2netv2_sv_zh-cn_16k-common/repo"
                  "?Revision=master&FilePath=pretrained_eres2netv2.ckpt")
ERES2NETV2_SHA256 = "0eb4057106b2573dd7b132cf0c36273ab29afd192c1610f80baa9c556dbb963c"
SPEAKERLAB_COMMIT = "065629c"
LEADERBOARD_COMMIT = "2cc0ea1"


def _unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    return v / np.linalg.norm(v)


class WavLMSV:
    name = "wavlm"

    def __init__(self, leaderboard_dir, device="cpu"):
        sys.path.insert(0, os.path.join(leaderboard_dir, "transformers"))
        import torch
        from score_similarity import (WavLMSeedTtsEmbedder, _resolve_wavlm_seed_tts_checkpoint, WAVLM_SEED_TTS_REPO_ID,
                                      WAVLM_SEED_TTS_FILENAME, WAVLM_SEED_TTS_SHA256, WAVLM_BACKBONE_CONFIG_ID)
        from transformers.audio_utils import load_audio
        ck = _resolve_wavlm_seed_tts_checkpoint(None, WAVLM_SEED_TTS_REPO_ID, WAVLM_SEED_TTS_FILENAME, WAVLM_SEED_TTS_SHA256)
        self.m = WavLMSeedTtsEmbedder(ck, WAVLM_BACKBONE_CONFIG_ID, device, torch.float32)
        self.load = load_audio

    def embed(self, path):
        s = self.load(path, sampling_rate=16000)[: 30 * 16000]
        return _unit(self.m([s])[0].numpy())


class ERes2NetV2SV:
    name = "eres2netv2"

    def __init__(self, speakerlab_dir, ckpt, device="cpu"):
        import torch
        sys.path.insert(0, speakerlab_dir)
        from speakerlab.models.eres2net.ERes2NetV2 import ERes2NetV2
        h = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
        if h != ERES2NETV2_SHA256:
            raise RuntimeError(f"ERes2NetV2 权重校验失败：{h}")
        m = ERes2NetV2(feat_dim=80, embedding_size=192, baseWidth=26, scale=2, expansion=2)
        m.load_state_dict(torch.load(ckpt, map_location="cpu"))
        self.m = m.to(device).eval(); self.device = device; self.torch = torch

    def embed(self, path):
        import soundfile as sf
        import torchaudio.compliance.kaldi as Kaldi
        import torchaudio.functional as AF
        x, fs = sf.read(path, dtype="float32", always_2d=True)   # 与 torchaudio.load 相同的 [-1, 1] 浮点；新版 torchaudio.load 依赖 torchcodec
        wav = self.torch.from_numpy(x[:, :1].T.copy())
        if fs != 16000:
            wav = AF.resample(wav, fs, 16000)
        feat = Kaldi.fbank(wav, num_mel_bins=80, sample_frequency=16000, dither=0)
        feat = feat - feat.mean(0, keepdim=True)
        with self.torch.no_grad():
            e = self.m(feat.unsqueeze(0).to(self.device)).squeeze(0).cpu().numpy()
        return _unit(e)


class ECAPASV:
    name = "ecapa"

    def __init__(self, savedir="sb_ecapa", device="cpu"):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.m = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", savedir=savedir, run_opts={"device": device})
        self.device = device; self.torch = torch

    def embed(self, path):
        import librosa
        w, _ = librosa.load(path, sr=16000)
        e = self.m.encode_batch(self.torch.tensor(w)[None].to(self.device)).squeeze().detach().cpu().numpy()
        return _unit(e)


def ensure_eres2netv2(ckpt):
    if not os.path.exists(ckpt):
        import urllib.request
        os.makedirs(os.path.dirname(os.path.abspath(ckpt)), exist_ok=True)
        urllib.request.urlretrieve(ERES2NETV2_URL, ckpt)
    return ckpt


def load_models(leaderboard_dir, speakerlab_dir, eres_ckpt, device="cpu", ecapa_savedir="sb_ecapa"):
    return {"wavlm": WavLMSV(leaderboard_dir, device),
            "eres2netv2": ERes2NetV2SV(speakerlab_dir, ensure_eres2netv2(eres_ckpt), device),
            "ecapa": ECAPASV(ecapa_savedir, device)}
