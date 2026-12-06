# w04_ref_sensitivity：参考音频敏感性分析

第四周。第三周每个说话人只用 1 条参考音频，零样本与 LoRA 共用这一条，SIM / SECS 也是拿合成结果与它比较。
本实验检验第三周的结论是否依赖于这条参考：

1. 换参考：每人 3 条预留参考（`data/aishell3/splits/<说话人>/ref_clips.txt`）各跑一遍零样本与 LoRA，看指标与结论随参考的变化。
2. 换相似度的比较对象：除对参考音频的相似度外，另算对同句真人录音、对该说话人其他真人录音平均嵌入（留一）的相似度，后者不偏向任何一条参考。
3. 参考 r1 与第三周相同，可顺带检验第三周结果能否复现。

重点是第三周亮点二"微调增益受零样本克隆质量限制"：有 3 × 3 = 9 组"说话人 × 参考"后，可以看同一说话人换参考时，零样本质量与微调增益是否仍反向变化。

## 设置

| 项目 | 内容 |
|---|---|
| 模型 | 不训练，复用第三周 LoRA 权重（8 epoch）：SSB0005 来自第二轮，SSB0609、SSB0149 来自第三轮 |
| 系统 | 测试集：零样本、LoRA 1 / 5 / 30 分钟；难例集 hard30：零样本、LoRA 5 / 30 分钟（可关） |
| 参考音频 | 每人 3 条，r1 为第三周所用；合成参数与第三周相同 |
| 规模 | 63 个合成任务、2370 句；另有每条参考对应的真人录音清单 |
| 评测 | Paraformer CER；Whisper large-v3 CER；说话人嵌入 WavLM-Large（seed-tts-eval SIM 模型）与 ECAPA-TDNN |

相似度三种口径，均对 WavLM 与 ECAPA 各算一遍：

| 口径 | 比较对象 | 说明 |
|---|---|---|
| `sim_prompt` | 本次合成所用的参考音频 | 与第三周相同 |
| `sim_gt` | 同一句的真人录音 | 仅测试集 |
| `sim_centroid_loo` | 该说话人测试集真人录音的平均嵌入，不含同一句 | 不依赖参考；真人录音行即同一口径下的上限 |

全部音频的嵌入保存在 `speaker_embeddings.npz`，本地可按任意口径重算，不必再上 GPU。

## 运行

```bash
cd experiments/w04_ref_sensitivity/colab/round1_refs
# 同目录放入：3 个 aishell3_<说话人>_subsets.zip、weights_week3b.zip、weights_week3c.zip、hard30.txt
bash run_ref_colab.sh A100        # 含难例集，A100 约 3 小时
bash run_ref_colab.sh A100 0      # 不含难例集，约 2 小时
```

`DRY_RUN=1 python run_ref_sensitivity.py` 只检查数据、权重文件名与任务清单，不装环境、不合成，可在本地或 CPU 会话上先跑一遍。

| 输入 | Drive 位置 |
|---|---|
| `aishell3_<说话人>_subsets.zip` × 3 | `MyDrive/GPT-SoVITS-Data/` |
| `weights_week3b.zip` | `MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/week3b_outputs_20261204_032606/` |
| `weights_week3c.zip` | `MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/week3c_outputs_20261204_050912/` |
| `hard30.txt` | Drive 上的运行包 `MyDrive/GPT-SoVITS-Data/w4_refs_kit.zip` 内已附；也可由 `python -m fewshot_tts.data.seedtts` 生成 |

## 输出

`results_refs.zip` 中 `eval/` 下：

| 文件 | 内容 |
|---|---|
| `MODEL_<系统>_DATASET_<说话人>-<test|hard30>-r<1-3>.jsonl` | 合成清单 |
| `paraformer_metrics.json` | Paraformer 逐句转写与 CER |
| `taskbook_metrics.json` | Whisper 逐句转写与 CER，ECAPA 对参考 / 同句真人录音的 SECS |
| `speaker_embeddings.npz` | 全部音频的 WavLM 与 ECAPA 嵌入 |
| `similarity_summary.json` | 各清单三种口径的平均相似度 |

结果回来后，分析脚本放在 `analysis/`。

## 已知问题

- 本地 CPU 上计算的 WavLM 相似度与第三周 GPU 上的结果逐句相差最多约 0.014，均值相差约 0.003，属数值精度差异；本实验全部在同一 GPU 环境内比较。
- 未计算 UTMOS 与 Qwen3-ASR CER，本实验不需要。
