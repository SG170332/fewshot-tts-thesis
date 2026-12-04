#!/usr/bin/env bash
# 第三周实验·第三轮：新增 2 个说话人的数据量对比 + 难句实验
# 用法：./run_week3c_colab.sh [GPU类型，默认 A100] [epoch 列表，默认 2,8]
#   LoRA 只训一次到最大 epoch，中途保存各档权重；列表只决定评测哪几档
# 同目录需要：run_week3c_experiments.py、hard30.txt、
#            aishell3_SSB0609_subsets.zip、aishell3_SSB0149_subsets.zip（Drive: MyDrive/GPT-SoVITS-Data/）
# 可选（让 SSB0005 也参加难句实验）：aishell3_SSB0005_subsets.zip、weights_week3b.zip（第二轮输出）
set -uo pipefail

GPU_TYPE="${1:-A100}"
EPOCHS="${2:-2,8}"
SESSION="gsv-week3c"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${DIR}/week3c_outputs_$(date +%Y%m%d_%H%M%S)"

for f in run_week3c_experiments.py hard30.txt aishell3_SSB0609_subsets.zip aishell3_SSB0149_subsets.zip; do
  if [ ! -f "${DIR}/${f}" ]; then echo "缺少 ${f}"; exit 1; fi
done
mkdir -p "${OUT}"
echo "{\"epochs\": [${EPOCHS}]}" > "${OUT}/week3c_config.json"

cleanup() { echo "[week3c] 释放 Colab 会话 '${SESSION}' ..."; colab stop -s "${SESSION}" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[1/5] 创建 Colab ${GPU_TYPE} 会话（epoch: ${EPOCHS}）..."
colab new -s "${SESSION}" --gpu "${GPU_TYPE}" || { echo "创建会话失败"; exit 1; }

echo "[2/5] 上传数据 ..."
for f in hard30.txt aishell3_SSB0609_subsets.zip aishell3_SSB0149_subsets.zip; do
  colab upload -s "${SESSION}" "${DIR}/${f}" "/content/${f}" || exit 1
done
colab upload -s "${SESSION}" "${OUT}/week3c_config.json" /content/week3c_config.json || exit 1
if [ -f "${DIR}/aishell3_SSB0005_subsets.zip" ] && [ -f "${DIR}/weights_week3b.zip" ]; then
  colab upload -s "${SESSION}" "${DIR}/aishell3_SSB0005_subsets.zip" /content/aishell3_SSB0005_subsets.zip
  colab upload -s "${SESSION}" "${DIR}/weights_week3b.zip" /content/weights_week3b.zip
else
  echo "  未放 SSB0005 子集包或第二轮权重，难句实验只做两个新说话人"
fi

echo "[3/5] 运行（A100 约 1.5 小时，T4 约 4 小时）..."
colab exec -s "${SESSION}" --timeout 0 -f "${DIR}/run_week3c_experiments.py" 2>&1 | tee "${OUT}/colab_exec.log"
echo "[week3c] exec 退出码 = ${PIPESTATUS[0]}"

echo "[4/5] 下载结果 ..."
for f in stage_status.json run_week3c.log results_week3c.zip weights_week3c.zip; do
  colab download -s "${SESSION}" "/content/outputs/${f}" "${OUT}/${f}" || echo "  （未能下载 ${f}）"
done

echo "[5/5] 完成。各阶段状态："
cat "${OUT}/stage_status.json" 2>/dev/null || echo "（没有 stage_status.json）"
echo
echo "请把 ${OUT} 整个文件夹上传到 Google Drive：MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/"
ls -lh "${OUT}"
