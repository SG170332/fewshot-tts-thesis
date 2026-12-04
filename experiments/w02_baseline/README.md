# w02_baseline：部署与零样本、少样本复现

第二周。在 Colab / Kaggle 上部署 GPT-SoVITS，用 AISHELL-3 SSB0005 的 5 分钟数据按官方默认配置微调，与零样本合成对比，打通"预处理 → 训练 → 合成 → 评测"全流程。

## 设置

| 项目 | 内容 |
|---|---|
| 代码 | GPT-SoVITS commit `6d51ffc`；模型版本与超参数见 `colab/run_week2_reproduce.py` 开头 |
| 数据 | SSB0005 的 59 句、302 s，列表见 `data/aishell3/week2/train_5min_colab.list`；参考音频 SSB00050065 |
| 训练 | SoVITS 8 epoch、batch size 8；GPT 15 epoch、batch size 8；seed 1234，fp16 |
| 评测 | 3 句自拟测试文本；Paraformer CER、RTF；说话人相似度用 WavLM-base-plus-sv 与 ECAPA-TDNN |

第三周起改用 30 句以上的留出测试集与公开测试集，本实验只作为流程验证，结果不进入后续对比。

## 运行

- Colab：`bash colab/reproduce_week2_colab.sh T4`，同目录需要 `aishell3_SSB0005_5min.zip`，即 5 分钟子集与 3 条参考音频。
- Kaggle：把 `aishell3_SSB0005_5min.zip` 与 `colab/run_week2_reproduce.py` 上传为数据集（`kaggle/dataset-metadata.json`），再 `kaggle kernels push -p kaggle/`；两个 metadata 文件中的 `<kaggle-username>` 需替换为自己的 Kaggle 用户名；`kaggle_wrapper.py` 在 Kaggle 上重建 Colab 的 `/content` 目录结构后原样运行复现脚本。
- 说话人相似度在本地计算：`python analysis/sim_eval.py <解压后的结果目录>`，目录下需有 `data/ref_clips/` 与 `results/synth/`。

## 结果

| 文件 | 内容 |
|---|---|
| `results/experiment_report.json` | 训练耗时与显存峰值、逐句 Paraformer 转写、CER、RTF |
| `results/sim_report.json` | 逐句与平均的 WavLM / ECAPA 相似度，含真人录音之间的相似度作上限参照 |

3 句测试文本上零样本与微调的 CER 均为 0，区分不出差异；这是第三周建立评测协议的直接原因。

合成音频与权重：Drive `MyDrive/GPT-SoVITS-Outputs/week2_SSB0005_v2_default/`。
