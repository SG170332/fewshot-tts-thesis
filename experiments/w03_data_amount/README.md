# w03_data_amount：评测协议与数据量对比

第三周。确定评测协议，在 3 名说话人上比较 GPT-SoVITS v4 零样本与 LoRA 微调（1 / 5 / 30 分钟数据），并在难例集上检验稳定性。

## 周报表图与复现命令

| 周报内容 | 来源 | 本地重算 |
|---|---|---|
| 表 3 零样本基线，Seed-TTS-eval | `colab/round1_baseline` | `python analysis/table3_baseline.py` |
| 表 4 不同数据量下的结果 | `colab/round2_ssb0005`、`colab/round3_3spk`、`colab/taskbook_eval` | `python analysis/summarize.py` |
| 表 5 难例集上的结果 | `colab/round3_3spk`、`colab/taskbook_eval` | 同上 |
| 图 1 不同数据量下的 SIM 与 CER | 同表 4 | `python analysis/plot_fig1.py` |
| 2 / 8 epoch 对比 | 同表 4 | `summarize.py` 输出中的 `D|ep8vs2|*` |
| RTF | `colab/round3_3spk`，串行测量 | `results/round3_3spk/rtf_serial.json` |

命令在仓库根目录执行时，路径前加 `experiments/w03_data_amount/`。`summarize.py` 写出 `results/final_week3.json`，与周报数值逐项一致；`plot_fig1.py` 生成的图与周报图 1 逐像素一致。

## 统计口径

- CER：字级 micro 平均。主指标为 Paraformer；Whisper large-v3 为任务书口径；Qwen3-ASR 为排行榜口径。
- SIM：WavLM-Large，对参考音频计算；SECS：ECAPA-TDNN。
- 3 名说话人合并：测试集 30 + 50 + 50 = 130 句，难例集 3 × 30 = 90 句。
- 95% 置信区间：句子级 bootstrap 4000 次；Δ 为同句、同参考音频下与零样本的配对差值。

## 从头重跑

### 数据

```bash
# AISHELL-3 子集：SSB0005 的 5 分钟子集沿用第二周的 59 句，其余两人按统一规则划分
AISHELL3_META=<标注目录> python data/aishell3/build_ssb0005_week2.py <SSB0005 wav 目录> data/aishell3/week2 experiments/w03_data_amount/colab/round2_ssb0005
python -m fewshot_tts.data.aishell3 <AISHELL-3 根目录> SSB0609 experiments/w03_data_amount/colab/round3_3spk --meta <标注目录>
python -m fewshot_tts.data.aishell3 <AISHELL-3 根目录> SSB0149 experiments/w03_data_amount/colab/round3_3spk --meta <标注目录>

# Seed-TTS-eval 抽样
python -m fewshot_tts.data.seedtts <seed-tts-eval>/seedtts_testset/zh /tmp/seedtts_sub
(cd /tmp/seedtts_sub && zip -qr - zh_meta_200.lst zh_hard_100.lst prompt-wavs) > experiments/w03_data_amount/colab/round1_baseline/seedtts_zh_subset.zip
cp /tmp/seedtts_sub/hard30.txt experiments/w03_data_amount/colab/round3_3spk/
```

生成的列表与 `data/aishell3/splits/`、`data/seedtts/*.ids` 完全一致。第一轮与第二轮还需要 SSB0005 的子集包，复制一份到对应目录。

### 运行

| 步骤 | 命令 | 同目录需要 | A100 用时 |
|---|---|---|---|
| 第一轮：零样本基线 | `bash colab/round1_baseline/run_week3_colab.sh A100` | `aishell3_SSB0005_subsets.zip`、`seedtts_zh_subset.zip` | 约 1.4 h |
| 第二轮：SSB0005 数据量对比 | `bash colab/round2_ssb0005/run_week3b_colab.sh A100` | `aishell3_SSB0005_subsets.zip` | 约 1.1 h |
| 第三轮：SSB0609、SSB0149 与难例集 | `bash colab/round3_3spk/run_week3c_colab.sh A100 2,8` | 两人的子集包、`hard30.txt`；可选 SSB0005 子集包与第二轮的 `weights_week3b.zip`，SSB0005 才会参加难例集实验 | 约 2.7 h |
| 任务书指标补算 | `bash colab/taskbook_eval/run_week3_eval_colab.sh A100` | 第二、三轮的 `results_week3b.zip`、`results_week3c.zip` | 约 0.4 h |

每轮输出的 `results_*.zip` 中，`eval/` 下除音频外的文件即 `results/` 中对应目录的内容。

### 训练与合成配置

- GPT：全量微调 15 epoch，batch size 8。
- SoVITS：LoRA rank 32，作用于 CFM 的注意力层，batch size 固定为 1，训练 8 epoch。
- 学习率按 epoch 指数衰减，与总 epoch 数无关，因此一次训练到 8 epoch、中途保存的第 2 epoch 权重等价于单独训练 2 epoch。
- 合成：top_k 15，temperature 1.0，采样步数 32，按标点切分。

## 可复现程度

| 层次 | 能否复现 | 依据 |
|---|---|---|
| 由 `results/` 重算表 3、表 4、表 5 与图 1 | 能，结果完全一致 | 已在干净拷贝中重跑核对 |
| 数据划分与测试集抽样 | 能，完全一致 | 已从原始音频重新生成核对 |
| 从头训练、合成、评测 | 能跑通，数值会有小幅波动 | 见下 |

从头重跑时数值不保证逐位相同：GPU 上 fp16 训练与采样本身有非确定性；Colab 环境会更新，脚本安装的 PyTorch 与评测依赖、从 Hugging Face 下载的预训练权重没有锁定版本。运行中已知的两处环境问题，即任务书指标缺 CUDA 12 运行库、Paraformer 阶段卡住，分别由 `colab/taskbook_eval` 与 `analysis/paraformer_eval.py` 解决。结论层面的差异，如 SIM 提升、难例集 CER 上升，应在置信区间内保持一致。

## 大文件位置

Drive `MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/` 下：

| 文件夹 | 内容 |
|---|---|
| `week3_outputs_20261203_133309` | 第一轮 |
| `week3b_outputs_20261204_032606` | 第二轮，含 `weights_week3b.zip` |
| `week3c_outputs_20261204_050912` | 第三轮，含 `weights_week3c.zip` |
| `week3_eval_outputs_20261204_085339` | 任务书指标补算 |

## 已知问题

- 第一轮的 LoRA 部分沿用官方 WebUI 的 batch size，即显存 GB 数整除 8，A100 上为 5，2 epoch 只训练了 38～142 步。这部分结果作废，第一轮只用于表 3。
- 第二轮的 Paraformer 阶段在 Colab 上卡住，`results/round2_ssb0005/eval/paraformer_metrics.json` 由 `analysis/paraformer_eval.py` 在本地重算，已核对与 Colab 上的模型逐句一致。
- 第三轮的任务书指标在 Colab 上因缺少 CUDA 12 运行库失败，由 `colab/taskbook_eval` 补算。
- Paraformer 每句错误数由逐句 CER 乘以归一化后的字数还原；两种文本归一化在 1340 句中有 18 句字数不同，这些句子的错误数可能有 ±1 的出入。
- 第三轮合成为多进程并行，清单中每句的耗时不能用于计算 RTF；RTF 另做串行测量。
- `results/` 中的清单包含 Seed-TTS-eval 的测试文本；仓库公开前需确认该数据集的许可，必要时只保留句子 ID。
