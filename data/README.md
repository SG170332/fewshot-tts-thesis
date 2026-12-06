# 数据划分

只存放句子列表与抽样 ID，不含音频。生成脚本在 `src/fewshot_tts/data/`，重新生成的结果应与此处完全一致。

| 路径 | 内容 | 生成方式 |
|---|---|---|
| `aishell3/splits/<说话人>/` | 嵌套的 1 / 5 / 30 分钟训练列表、测试集、参考音频、统计信息 | SSB0609、SSB0149：`python -m fewshot_tts.data.aishell3`；SSB0005：`aishell3/build_ssb0005_week2.py` |
| `aishell3/splits/<说话人>/refs_w4.txt`、`refs_w4.json` | 第四周起使用的参考音频：第三周参考 r0 与随机抽取的 r1~r3，含描述指标 | `python -m fewshot_tts.data.refs` |
| `aishell3/week2/train_5min_colab.list` | 第二周使用的 SSB0005 5 分钟子集，SSB0005 划分的输入 | 第二周手工选定 |
| `seedtts/zh_meta_200.ids`、`zh_hard_100.ids`、`hard30.ids` | Seed-TTS-eval 中文常规集、难例集抽样及难例集前 30 句 | `python -m fewshot_tts.data.seedtts` |

| 说话人 | 性别 / 口音 | 总时长 | 1 / 5 / 30 分钟子集 | 测试集 |
|---|---|---|---|---|
| SSB0005 | 女 / 北方 | 40.7 min | 13 / 59 / 346 句 | 30 句 |
| SSB0609 | 男 / 北方 | 36.6 min | 15 / 65 / 374 句 | 50 句 |
| SSB0149 | 女 / 南方 | 36.0 min | 12 / 66 / 367 句 | 50 句 |

列表格式与 GPT-SoVITS 训练列表相同：`wavs/<文件名>|<说话人>|ZH|<文本>`。新增说话人时用同一脚本生成并放到 `aishell3/splits/` 下。

来源：AISHELL-3，OpenSLR SLR93，Apache-2.0；Seed-TTS-eval，BytedanceSpeech/seed-tts-eval。
