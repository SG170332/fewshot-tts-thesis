# w04_gpt_finetune：GPT 部分的微调方式

第四周。任务书要求“使用 LoRA 微调实现个性化合成”，而 GPT-SoVITS 官方只给 SoVITS 提供 LoRA，GPT 部分是全量微调。
第三周与参考音频实验都显示 30 分钟档读音变差，猜测来自 GPT 在少量数据上全量微调造成的过拟合。本实验回答两件事：

1. **冻结 GPT**（round1）：GPT 用底模、SoVITS 用第三周的 LoRA，与“全量 GPT + LoRA SoVITS”比较，判断读音变差是否来自 GPT 全量微调、音色提升还剩多少。不训练。
2. **GPT LoRA**（round2）：给 GPT 部分实现 LoRA，在 1 名说话人、1 档数据上跑通：能训练、合并后能推理、与第三周流程衔接无误。
   同时用第三周配置、同一随机种子重训一次全量 GPT，与第三周的权重比较，检验固定种子能否复现（任务书基础要求 (4)），并记录训练耗时与显存。

3. **补齐实验**（round3，`kaggle/round3_repeat/run_repeat.py`）：
   - 固定种子重复实验：同一 Kaggle T4、seed 1234，GPT 全量、GPT LoRA（3 人 × 5 分钟）与 SoVITS LoRA（SSB0609 × 5 分钟）各训两次，逐张量比较权重；全量 GPT 另与第三周 A100 权重比较；记录耗时与显存。
   - 冻结 GPT 补 1 分钟档；GPT LoRA（lr 1e-4）扩到 3 名说话人；串行 RTF（SSB0609、参考 r1、测试集前 20 句）。
4. **Whisper 补算**（round4，`kaggle/round4_taskbook/run_taskbook.py`）：任务书口径（Whisper large-v3 CER、ECAPA SECS），挂载前几次任务的输出重算。

三种处理方式（全量 / 冻结 / LoRA）在 3 人 × 1/5/30 分钟上、统一在 T4 上训练的完整对比放在第五周。

## 设置

| 项目 | 内容 |
|---|---|
| 代码 | GPT-SoVITS commit `6d51ffc` |
| 数据 | AISHELL-3 SSB0005、SSB0609、SSB0149，划分见 `data/aishell3/splits/`；参考音频 r1~r3 与参考音频实验相同（`refs_w4.*`） |
| 冻结 GPT | GPT = 底模 `s1v3.ckpt`；SoVITS = 第三周 LoRA（rank 32，8 epoch）；5 / 30 分钟两档 |
| GPT LoRA | 24 层的注意力 `in_proj_weight`、`out_proj` 与前馈层 `linear1`、`linear2`；rank 8、缩放系数 16（参照 Fed-PISA）；AdamW，学习率 1e-4 与 1e-3 两档只为确认量级；其余与官方 GPT 训练相同：15 epoch、batch 8、每 4 个 batch 更新一次、fp16、seed 1234 |
| 评测 | 与参考音频实验相同：测试集 + Seed-TTS-eval 难例集 hard30；Paraformer CER；WavLM、ERes2NetV2、ECAPA 相似度；Δ 为同说话人、同参考、同一句的配对差值 |

## GPT LoRA 的实现

`kaggle/round2_gpt_lora/gpt_lora.py`。GPT 的注意力层在训练时把 `in_proj_weight` 和 `out_proj.weight` 直接传给
`F.multi_head_attention_forward`，不经过 `Linear.forward`，PEFT 外挂在 Linear 上的 LoRA 对注意力层不起作用；推理时
`T2SBlock` 又直接从权重构建网络。因此用 `torch.nn.utils.parametrize` 把目标权重改写成 `W = W0 + (α/r)·B·A`：
任何读取权重的地方拿到的都是带增量的权重。训练结束后 `merge_lora()` 把增量合并回原权重、去掉参数化，
state_dict 与官方 ckpt 同构（键名相同，顺序不同），推理代码不用改。

已在 CPU 上用真实结构（24 层、512 维）验证：注入后输出与原模型逐位相同；梯度到达注意力 in_proj、out_proj 与前馈层的 LoRA 参数，
原权重无梯度；合并前后输出一致；合并后推理块读到的是合并后的权重。可训练参数 1,572,864，占 GPT 部分 7,760 万参数的 2.0%。

训练入口 `s1_train_lora.py` 与官方 `s1_train.py` 的差别：只训练 LoRA 参数；优化器改为 AdamW（官方 ScaledAdam 按参数自身幅值缩放更新量，
LoRA 的 B 矩阵初始为 0，用它几乎不更新）；单卡 DDP（数据模块的 `DistributedBucketSampler` 需要进程组）。

## 周报表图与复现命令

| 周报内容 | 来源 | 本地重算 |
|---|---|---|
| 表 5、表 6 冻结 GPT 对比 | `kaggle/round1_freeze_gpt`，结果 `results/freeze/` | `python analysis/summarize_freeze.py` |
| 表 7 GPT LoRA 跑通、固定种子重训 | `kaggle/round2_gpt_lora`，结果 `results/gpt_lora/` | `python analysis/summarize_gpt_lora.py` |
| 周报表 2 的 1 分钟行、表 4（3 人）、固定种子重复实验、RTF | `kaggle/round3_repeat`，结果 `results/repeat/` | `python analysis/summarize_repeat.py` |
| Whisper CER（任务书口径） | `kaggle/round4_taskbook`，结果在各 `results/*/eval/taskbook_metrics.json` | 同上各脚本（`load` 自动读取） |

命令在仓库根目录执行时，路径前加 `experiments/w04_gpt_finetune/`。全量 GPT 与零样本的结果取自 `experiments/w04_ref_sensitivity/results/`。

## 运行（Kaggle GPU T4×2）

输入沿用参考音频实验的 Kaggle 数据集 `<用户名>/thesis-w4-refs-data`（数据、参考音频、第三周权重、评测模型），不重新上传。
Kaggle 脚本任务只能上传一个代码文件，`push_kernel.py` 把运行脚本与用到的源文件嵌进 `kaggle_wrapper.py` 后推送，
并按排队规则盯到开始运行：每 5 分钟查一次状态，仍在 QUEUED 就删掉重提。

| 步骤 | 命令（在 `kaggle/` 下） | 用时 |
|---|---|---|
| 冻结 GPT | `python push_kernel.py round1_freeze_gpt/run_freeze_gpt.py thesis-w4-frzgpt --log run_frzgpt.log --zip results_frzgpt.zip` | 约 2.5 h |
| GPT LoRA | `python push_kernel.py round2_gpt_lora/run_gpt_lora.py thesis-w4-gptlora --log run_gptlora.log --zip results_gptlora.zip --extra round2_gpt_lora/s1_train_lora.py --extra round2_gpt_lora/gpt_lora.py` | 约 1.5 h |
| 补齐实验 | `python push_kernel.py round3_repeat/run_repeat.py thesis-w4-repeat --log run_repeat.log --zip results_repeat.zip --extra round3_repeat/s1_train_lora.py --extra round3_repeat/gpt_lora.py` | 约 2 h |
| Whisper 补算 | `python push_kernel.py round4_taskbook/run_taskbook.py thesis-w4-taskbook2 --raw --main-src round1_freeze_gpt/run_freeze_gpt.py --kernel-source <用户名>/thesis-w4-repeat --no-dataset`（`RUNS` 与 `--kernel-source` 按要补算的任务改） | 约 45 min |

结果：`kaggle kernels output <用户名>/<kernel 名> -p <目录>`，得到 `outputs/results_*.zip`（含合成音频）。

## 大文件位置

合成音频与 GPT 权重在 Kaggle 任务的输出里（`sdgc233/thesis-w4-frzgpt`、`sdgc233/thesis-w4-gptlora`、`sdgc233/thesis-w4-repeat`）；非音频结果已入库，并同步到 Drive `MyDrive/GPT-SoVITS-Outputs/w04/`。

## 已知问题

- 任务书口径的 Whisper 评测（`6b_taskbook`）在 Kaggle 上先后因 CUDA 12 运行库路径（`nvidia.cublas.lib` 是命名空间包，没有 `__file__`）
  和评测环境缺 `zhconv` 失败，均已修正，并由 round4 补算。
- 固定种子在同一种 GPU 上也不能完全复现：GPT 部分 SSB0609、SSB0149 两次权重逐位相同，SSB0005 有微小差异；SoVITS LoRA 两次权重不同。
  原因待查（可能是 CUDA 非确定性算子），对合成结果的影响未测。
- round1、round2 并行合成拉长了每句耗时，不计算 RTF；RTF 由 round3 串行单独测量。
