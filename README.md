# 基于少样本学习的个性化语音合成技术

本科毕业设计仓库，存放整个毕设过程中的实验代码、数据划分、评测结果与文档。以 GPT-SoVITS 为基础，研究用少量目标说话人语音做 LoRA 微调，与零样本克隆比较音色相似度、准确率、稳定性与推理速度。

## 任务书要求与进度

| 任务书要求 | 对应实验 | 状态 |
|---|---|---|
| 部署 GPT-SoVITS，复现零样本与少样本合成 | [`w02_baseline`](experiments/w02_baseline) | 完成 |
| 建立评测协议：公开测试集与固定指标 | [`w03_data_amount`](experiments/w03_data_amount) | 完成 |
| 3 名说话人，1 / 5 / 30 分钟 LoRA 微调与零样本对比 | [`w03_data_amount`](experiments/w03_data_amount) | 完成 |
| CER、SECS、RTF | [`w03_data_amount`](experiments/w03_data_amount) | 完成 |
| 质量随数据量变化的曲线 | [`w03_data_amount`](experiments/w03_data_amount) 图 1 | 完成 |
| MOS 主观评测，不少于 5 名听者，MOSNet 辅助 | — | 未开始，目前只有 UTMOS 自动预测 |
| 固定随机种子并重复实验，记录显存与训练耗时 | 全部实验 seed 1234；重复实验见 [`w04_gpt_finetune`](experiments/w04_gpt_finetune) | 进行中 |

| 周 | 内容 | 产出 |
|---|---|---|
| 1 | 语音合成基础与 GPT-SoVITS 架构 | [周报](docs/weekly/w01.md) |
| 2 | 环境部署，零样本与 5 分钟微调复现 | `experiments/w02_baseline`，[周报](docs/weekly/w02.md) |
| 3 | 评测协议，3 名说话人的数据量对比 | `experiments/w03_data_amount`，[周报](docs/weekly/w03.md) |
| 4 | 参考音频对照；GPT 微调方式调研、冻结 GPT 对比、GPT LoRA 实现 | `experiments/w04_ref_sensitivity`、`experiments/w04_gpt_finetune`，[周报](docs/weekly/w04.md) |

## 目录

```
src/fewshot_tts/   可复用代码，pip install -e . 后在任何实验中 import
  data/              数据划分：AISHELL-3 说话人子集、参考音频随机抽取、Seed-TTS-eval 抽样
  results.py         读取 Colab 评测清单，整理为逐句记录
  stats.py           句子级 bootstrap 置信区间与配对差值
  speaker.py         说话人嵌入：WavLM-Large、ERes2NetV2、ECAPA-TDNN
  plotting.py        论文插图统一样式
data/              实际使用的数据划分：句子列表与抽样 ID，不含音频
experiments/       每个实验一个目录：GPU 端脚本、本地分析、结果
  _template/         新实验的目录模板
docs/              周报存档、开题报告、论文材料、开发约定
```

新增实验的步骤与约定见 [`docs/conventions.md`](docs/conventions.md)。

## 快速开始

```bash
pip install -e .
git clone https://github.com/huggingface/open-tts-leaderboard.git && git -C open-tts-leaderboard checkout 2cc0ea1
export OPEN_TTS_LEADERBOARD=$PWD/open-tts-leaderboard

# 由仓库内的结果重算第三周周报的表 3、表 4、表 5 与图 1
python experiments/w03_data_amount/analysis/table3_baseline.py
python experiments/w03_data_amount/analysis/summarize.py
python experiments/w03_data_amount/analysis/plot_fig1.py
```

## 固定版本

| 项目 | 版本 |
|---|---|
| GPT-SoVITS | commit `6d51ffc` |
| open-tts-leaderboard | commit `2cc0ea1` |
| 随机种子 | 1234 |
| 数据 | AISHELL-3（Apache-2.0）、Seed-TTS-eval，均需自行下载 |

音频、模型权重与原始数据不入库，存放在 Google Drive `MyDrive/GPT-SoVITS-Outputs/`，各实验 README 写明对应的文件夹。

## 关于本仓库

本仓库为公开镜像，内容与开发仓库同步。Seed-TTS-eval 未声明许可，其测试文本及对应的逐句转写未包含在内，相关结果只保留汇总数值；
因此第三周的表 3 可直接重算，表 5 与难例集上的配对差值需要自行生成 Seed-TTS-eval 子集并重跑实验，汇总结果见 `experiments/w03_data_amount/results/final_week3.json`。
