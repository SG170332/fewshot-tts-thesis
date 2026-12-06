# 开发约定

## 新增一个实验

1. 复制模板：`cp -r experiments/_template experiments/wNN_<主题>`。`NN` 为开始的周次，主题用英文小写加下划线，如 `w05_freeze_gpt`。
2. GPU 端脚本放 `colab/` 或 `kaggle/`，每轮运行一个子目录；脚本跑过一次后不再修改，需要改动就新建一轮，保证结果能追溯到当时的代码。
3. 本地统计与画图放 `analysis/`，从 `results/` 读入，输出也写回 `results/`。
4. 填写实验 README：目的、设置、运行方式、结果与周报表图的对应、大文件在 Drive 上的位置、已知问题。
5. 在根目录 README 的进度表中登记。

## 什么放进 src/fewshot_tts

- 已经被两个及以上实验使用，或者明显会被复用的代码，如数据划分、结果读取、统计、作图样式。
- 移入前后要验证输出一致；`stats.py` 的随机数按调用顺序消耗，改动调用顺序会改变置信区间的末位。
- GPU 端脚本完整可运行，但每个脚本自成一体，便于单文件上传到 Colab。第三周 `round3_3spk` 中的并行合成调度 `infer_pool`、任务书指标与 Paraformer 评测会被后续实验复用，下一个 GPU 实验用到时再抽成共享模块，并在 GPU 上验证一次。

## 结果入库规则

| 入库 | 不入库 |
|---|---|
| 评测清单 `MODEL_*.jsonl`，含转写、SIM 等逐句结果 | 合成音频、真人录音 |
| 指标汇总 JSON：Paraformer、UTMOS、任务书指标、RTF | 模型权重 `*.pth`、`*.ckpt` |
| 运行状态 `stage_status.json`、`train_metrics.json`、`gpu_info.txt` | 数据包 `*.zip` |
| 周报与论文用的图，PNG 与 PDF | 训练日志全文 |

不入库的文件放在 Google Drive `MyDrive/GPT-SoVITS-Outputs/<实验文件夹>/`，在实验 README 里写明文件夹名。

## 统一口径

- 随机种子 1234：训练、合成、测试集抽样、bootstrap。
- CER 为字级 micro 平均，主指标用 Paraformer（SeACo-Paraformer large），任务书口径用 Whisper large-v3。
- SIM 用 Seed-TTS-eval 的 WavLM-Large 模型（主指标），另报 ERes2NetV2（中文）；SECS 用 SpeechBrain ECAPA-TDNN。见 `fewshot_tts.speaker`。
- 参考音频：同一说话人的另一句话，随机抽取（seed 1234），每人 3 条分别报告并取平均。见 `fewshot_tts.data.refs`。
- 多个说话人合并统计；置信区间用句子级 bootstrap 4000 次；与基线比较时用同句、同参考音频的配对差值。
- 文本归一化用 open-tts-leaderboard commit `2cc0ea1` 的 `cjk_normalizer`。

## 运行环境

- 本地分析：Python 3.10 及以上，`pip install -e .`；需要 Paraformer 时 `pip install -e ".[asr]"`。
- GPU：Colab 通过命令行工具 `colab` 运行，各实验的 `run_*_colab.sh` 负责创建会话、上传、执行、下载与释放；Kaggle 通过 `kaggle kernels push` 运行。
- 作图字体：Liberation Serif 与 Noto Serif CJK SC。

## 公开镜像

`main` 每次推送后，`.github/workflows/mirror.yml` 把当前文件快照同步到公开仓库 `SG170332/fewshot-tts-thesis`：
不带本仓库的提交历史，提交作者统一为 `mirror`；`tools/mirror/sanitize.py` 去掉 Seed-TTS-eval 测试文本与飞书链接。
新增的结果文件若含第三方未授权公开的文本，需在 `sanitize.py` 中补充规则。手动触发：Actions → mirror → Run workflow。
