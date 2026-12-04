#!/usr/bin/env bash
# 第三周补评测：给第二、三轮的合成音频补算 Whisper CER 和 SECS（不训练、不合成）
# 用法：./run_week3_eval_colab.sh [GPU类型，默认 L4]
# 同目录需要：run_week3_eval.py、results_week3b.zip（第二轮输出）、results_week3c.zip（第三轮输出）
set -uo pipefail
GPU_TYPE="${1:-L4}"; SESSION="gsv-week3-eval"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; OUT="${DIR}/week3_eval_outputs_$(date +%Y%m%d_%H%M%S)"
for f in run_week3_eval.py results_week3b.zip results_week3c.zip; do [ -f "${DIR}/${f}" ] || { echo "缺少 ${f}"; exit 1; }; done
mkdir -p "${OUT}"
cleanup() { colab stop -s "${SESSION}" >/dev/null 2>&1 || true; }; trap cleanup EXIT
colab new -s "${SESSION}" --gpu "${GPU_TYPE}" || exit 1
for f in results_week3b.zip results_week3c.zip; do colab upload -s "${SESSION}" "${DIR}/${f}" "/content/${f}" || exit 1; done
colab exec -s "${SESSION}" --timeout 0 -f "${DIR}/run_week3_eval.py" 2>&1 | tee "${OUT}/colab_exec.log"
for f in eval_status.json run_week3_eval.log taskbook_metrics_week3b.json taskbook_metrics_week3c.json taskbook_week3b.log taskbook_week3c.log; do
  colab download -s "${SESSION}" "/content/outputs/${f}" "${OUT}/${f}" || echo "（未能下载 ${f}）"
done
cat "${OUT}/eval_status.json" 2>/dev/null; echo; echo "请把 ${OUT} 上传到 Drive：MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/"
