#!/usr/bin/env bash
# 第三周实验一键脚本（本机执行，通过 colab CLI 完成）
# 用法：./run_week3_colab.sh [GPU类型，默认 T4，可选 L4/A100]
# 同目录需要：run_week3_experiments.py、aishell3_SSB0005_subsets.zip、seedtts_zh_subset.zip
#（两个 zip 在 Google Drive 的 MyDrive/GPT-SoVITS-Data/ 里，下载后放到本目录）
set -uo pipefail

GPU_TYPE="${1:-T4}"
SESSION="gsv-week3"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${DIR}/week3_outputs_$(date +%Y%m%d_%H%M%S)"

for f in run_week3_experiments.py aishell3_SSB0005_subsets.zip seedtts_zh_subset.zip; do
  if [ ! -f "${DIR}/${f}" ]; then
    echo "缺少 ${f}：请从 Google Drive 的 MyDrive/GPT-SoVITS-Data/ 下载到 ${DIR}/ 后重试"; exit 1
  fi
done
mkdir -p "${OUT}"

cleanup() {
  echo "[week3] 释放 Colab 会话 '${SESSION}' ..."
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[1/5] 创建 Colab ${GPU_TYPE} 会话 '${SESSION}' ..."
colab new -s "${SESSION}" --gpu "${GPU_TYPE}" || { echo "创建会话失败"; exit 1; }

echo "[2/5] 上传数据包 ..."
colab upload -s "${SESSION}" "${DIR}/aishell3_SSB0005_subsets.zip" /content/aishell3_SSB0005_subsets.zip || exit 1
colab upload -s "${SESSION}" "${DIR}/seedtts_zh_subset.zip" /content/seedtts_zh_subset.zip || exit 1

echo "[3/5] 运行：环境 → 预处理 → 1/5/30 分钟 v4 LoRA 微调 → 合成 → 评测（T4 约 2~2.5 小时）..."
colab exec -s "${SESSION}" --timeout 0 -f "${DIR}/run_week3_experiments.py" 2>&1 | tee "${OUT}/colab_exec.log"
RC=${PIPESTATUS[0]}
echo "[week3] exec 退出码 = ${RC}"

echo "[4/5] 下载结果到 ${OUT} ..."
for f in stage_status.json run_week3.log results_week3.zip weights_week3.zip bench_wavs_week3.zip; do
  colab download -s "${SESSION}" "/content/outputs/${f}" "${OUT}/${f}" || echo "  （未能下载 ${f}）"
done

echo "[5/5] 完成。各阶段状态："
cat "${OUT}/stage_status.json" 2>/dev/null || echo "（没有 stage_status.json）"
echo
echo "请把 ${OUT} 整个文件夹上传到 Google Drive：MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/"
ls -lh "${OUT}"
