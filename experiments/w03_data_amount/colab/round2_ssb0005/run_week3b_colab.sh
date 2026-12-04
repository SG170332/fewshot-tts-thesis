#!/usr/bin/env bash
# 第三周实验·第二轮：固定 batch size=1，比较 LoRA 训练 2 / 8 个 epoch（1/5/30 分钟子集）
# 用法：./run_week3b_colab.sh [GPU类型，默认 T4]
# 同目录需要：run_week3b_experiments.py、aishell3_SSB0005_subsets.zip
# 可选：w2_weights_bundle.zip（第二周 v2 全量微调权重，即 Drive 里
#       GPT-SoVITS-Outputs/week2_SSB0005_v2_default/weights_bundle.zip，下载后改名放到本目录）
set -uo pipefail

GPU_TYPE="${1:-T4}"
SESSION="gsv-week3b"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${DIR}/week3b_outputs_$(date +%Y%m%d_%H%M%S)"

for f in run_week3b_experiments.py aishell3_SSB0005_subsets.zip; do
  if [ ! -f "${DIR}/${f}" ]; then echo "缺少 ${f}（子集包在 Drive 的 MyDrive/GPT-SoVITS-Data/）"; exit 1; fi
done
mkdir -p "${OUT}"

cleanup() { echo "[week3b] 释放 Colab 会话 '${SESSION}' ..."; colab stop -s "${SESSION}" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[1/5] 创建 Colab ${GPU_TYPE} 会话 ..."
colab new -s "${SESSION}" --gpu "${GPU_TYPE}" || { echo "创建会话失败"; exit 1; }

echo "[2/5] 上传数据 ..."
colab upload -s "${SESSION}" "${DIR}/aishell3_SSB0005_subsets.zip" /content/aishell3_SSB0005_subsets.zip || exit 1
if [ -f "${DIR}/w2_weights_bundle.zip" ]; then
  colab upload -s "${SESSION}" "${DIR}/w2_weights_bundle.zip" /content/w2_weights_bundle.zip || echo "  （第二周权重上传失败，跳过对照组）"
else
  echo "  未找到 w2_weights_bundle.zip，跳过 v2 全量微调对照组"
fi

echo "[3/5] 运行（T4 约 1~1.5 小时）..."
colab exec -s "${SESSION}" --timeout 0 -f "${DIR}/run_week3b_experiments.py" 2>&1 | tee "${OUT}/colab_exec.log"
echo "[week3b] exec 退出码 = ${PIPESTATUS[0]}"

echo "[4/5] 下载结果 ..."
for f in stage_status.json run_week3.log results_week3b.zip weights_week3b.zip; do
  colab download -s "${SESSION}" "/content/outputs/${f}" "${OUT}/${f}" || echo "  （未能下载 ${f}）"
done

echo "[5/5] 完成。各阶段状态："
cat "${OUT}/stage_status.json" 2>/dev/null || echo "（没有 stage_status.json）"
echo
echo "请把 ${OUT} 整个文件夹上传到 Google Drive：MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/"
ls -lh "${OUT}"
