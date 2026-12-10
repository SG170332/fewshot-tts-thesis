# w04_ref_sensitivity：参考音频敏感性分析

第四周。第三周每个说话人只用 1 条参考音频，零样本与 LoRA 共用这一条，SIM / SECS 也是拿合成结果与它比较，
结论可能混入了这条参考的影响。本实验按主流零样本 TTS 评测的做法重选参考，并换用不依赖参考的相似度口径，检验第三周的结论：

- 亮点二"微调增益受零样本克隆质量限制"：3 个说话人 × 3 条参考，看同一说话人换参考时零样本质量与微调增益是否仍反向变化。
- 亮点三"微调降低难句稳定性"：难例集上的 CER 差异是否随参考变化。
- 第三周结果能否复现：第三周的参考 r0 再跑一遍测试集。

## 参考音频的选取

文献做法：参考取自同一说话人的另一句话，随机抽取，多次结果取平均。
VALL-E 在 LibriSpeech test-clean 上为每句随机选同一说话人的另一句、截 3 s 作参考，实验跑三次取平均；
E2 TTS 取随机一句的最后 3 s；CosyVoice 在 AISHELL-3 测试集上为每句随机选参考。

本实验（`fewshot_tts.data.refs`，结果见 `data/aishell3/splits/<说话人>/refs_w4.*`）：

| 项目 | 规则 |
|---|---|
| 候选池 | 同一说话人、不在训练集（30 分钟全集）与测试集中、峰值 < 0.999、文本非空、时长 3~10 s（GPT-SoVITS 对参考音频的硬限制），排除第三周参考 |
| 抽取 | 候选池按句子 ID 排序，`random.Random(1234).sample(候选池, 3)`，记为 r1、r2、r3 |
| 汇报 | 各条参考分别报告，再给 3 条的均值与标准差；r0 只用于复现检验，不计入均值 |
| 描述指标 | 时长、峰值与 RMS 电平、估计信噪比；分析时另算与说话人平均声纹的相似度（代表性） |

| 说话人 | 候选池 | r0（第三周） | r1 | r2 | r3 |
|---|---|---|---|---|---|
| SSB0005 | 76 | SSB00050065，5.37 s | SSB00050434，5.58 s | SSB00050383，6.54 s | SSB00050067，4.41 s |
| SSB0609 | 24 | SSB06090002，4.88 s | SSB06090416，6.52 s | SSB06090404，3.23 s | SSB06090006，4.74 s |
| SSB0149 | 18 | SSB01490001，5.92 s | SSB01490417，6.09 s | SSB01490404，5.68 s | SSB01490003，4.02 s |

## 相似度模型

| 模型 | 用途 | 理由 |
|---|---|---|
| WavLM-Large + ECAPA 头（`wavlm`） | 主指标 | Seed-TTS-eval 规定的 SIM 模型，后续论文沿用，结果可与文献和第三周比较 |
| ERes2NetV2，20 万中文说话人（`eres2netv2`） | 第二意见 | 中文数据训练；CosyVoice 系列以 ERes2Net 报告说话人相似度 |
| SpeechBrain ECAPA-TDNN（`ecapa`） | 任务书 SECS | 任务书指定 |

区分能力检验（`analysis/speaker_model_check.py`，结果 `results/speaker_model_check.json`）：AISHELL-3 中另取 24 名说话人（12 女 12 男，不含本课题 3 人），每人 12 句，全部两两配对。

| 模型 | EER（%） | 同性别 EER（%） | AUC |
|---|---|---|---|
| WavLM | 3.09 | 4.35 | 0.9964 |
| ERes2NetV2 | 0.25 | 0.33 | 1.0000 |
| ECAPA | 3.79 | 5.37 | 0.9941 |

ERes2NetV2 在中文数据上的区分能力明显更强；但其训练数据未公开，可能包含 AISHELL-3，此结果可能偏乐观。三种模型都报告，以 WavLM 为主、ERes2NetV2 为辅。

相似度按三种比较对象计算（全部音频的嵌入保存在 `speaker_embeddings.npz`，本地可重算）：

| 口径 | 比较对象 | 说明 |
|---|---|---|
| `sim_prompt` | 本次合成所用的参考音频 | 与第三周、与文献相同 |
| `sim_gt` | 同一句的真人录音 | 仅测试集 |
| `sim_centroid_loo` | 该说话人测试集真人录音的平均嵌入，不含同一句 | 不依赖参考；真人录音行即同一口径下的上限 |

## 规模

| 数据 | 系统 | 参考 | 句数 |
|---|---|---|---|
| 测试集 30 / 50 / 50 句 | 零样本、LoRA 1 / 5 / 30 分钟（8 epoch） | r0~r3 | 2080 |
| 难例集 hard30（可关） | 零样本、LoRA 5 / 30 分钟 | r1~r3 | 810 |

共 75 个合成任务、2890 句，不训练，LoRA 权重来自第三周。

## 周报表图与复现命令

| 第四周周报内容 | 本地重算 |
|---|---|
| 表 1 测试集、表 2 难例集、表 3 第三周亮点的复核 | `python analysis/summarize_refs.py` → `results/summary_refs.json` |
| 图 1 配对差值随数据量变化、图 2 零样本差距与微调提升 | `python analysis/plot_refs.py` → `docs/weekly/figures/w04_fig*.png` |

命令在仓库根目录执行时，路径前加 `experiments/w04_ref_sensitivity/`。逐句记录由 `fewshot_tts.refeval` 从 `results/eval/` 读取：
Paraformer 编辑距离按 GPU 端相同的去标点规则重算，三种相似度由 `speaker_embeddings.npz` 计算。
`results/eval/taskbook_metrics.json`（Whisper CER、ECAPA SECS）来自单独补跑的 Kaggle 任务 `thesis-w4-taskbook`：主运行的这一步因 CUDA 12 运行库探测失败而跳过。

## 运行

运行包 `w4_refs_kit.zip` 由 `build_kit.py` 生成，存放在 Drive `MyDrive/GPT-SoVITS-Data/`。另需从 Drive 下载 3 个说话人数据包与 2 个权重包放进运行包目录，见包内 `使用说明.txt`。

| 平台 | 命令 | 估计用时 |
|---|---|---|
| Kaggle GPU T4×2 | `bash kaggle/run_ref_kaggle.sh <Kaggle 用户名>` | 4~6 小时 |
| Colab A100 | `bash run_ref_colab.sh A100` | 约 3.5 小时 |

末尾加参数 `0` 不做难例集。`DRY_RUN=1 python run_ref_sensitivity.py` 只检查数据、权重与任务清单，不装环境、不合成。

多 GPU：脚本自动识别 GPU 数量；每张卡的并发数按单进程显存（约 4.6 GB）计算，T4 每卡 2 个，全局最多 4 个；
评测时 GPU 0 依次做说话人嵌入与 Whisper 转写，GPU 1 同时做 Paraformer 转写。
Kaggle 上 `kaggle/kaggle_wrapper.py` 把数据集中的输入链接到 `/content`，主脚本不变；Kaggle 自动解压 zip 时，主脚本也能直接读取解压后的目录。

## 输出

`results_refs.zip` 中 `eval/` 下：

| 文件 | 内容 |
|---|---|
| `MODEL_<系统>_DATASET_<说话人>-<test|hard30>-r<0-3>.jsonl` | 合成清单 |
| `paraformer_metrics.json` | Paraformer 逐句转写与 CER |
| `taskbook_metrics.json` | Whisper 逐句转写与 CER，ECAPA 对参考与同句真人录音的 SECS |
| `speaker_embeddings.npz` | 全部音频的 WavLM、ERes2NetV2、ECAPA 嵌入 |
| `similarity_summary.json` | 各清单三种口径、三个模型的平均相似度 |

非音频部分已入库到 `results/`（`results/eval/` 为清单与指标）；含音频的完整结果在 Kaggle 任务 `sdgc233/thesis-w4-refs` 的输出里。

## 已知问题

- 本地 CPU 与第三周 GPU 上计算的 WavLM 相似度逐句相差最多约 0.014，均值相差约 0.003，属数值精度差异；本实验全部在同一环境内比较。
- 并行合成拉长了每句耗时，本实验不计算 RTF；未计算 UTMOS 与 Qwen3-ASR CER。
- GPU 端的合成与转写代码沿用第三周，未在 GPU 上重新验证；多 GPU 调度只在本地用模拟进程验证过分配逻辑。
