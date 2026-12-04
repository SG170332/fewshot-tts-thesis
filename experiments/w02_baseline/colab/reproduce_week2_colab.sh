#!/usr/bin/env bash
# 第二周基线实验一键复现脚本（本机执行，通过 colab CLI 自动完成）
# 用法：
#   ./reproduce_week2_colab.sh [GPU类型，默认 T4，可选 L4/A100]
set -euo pipefail

GPU_TYPE="${1:-T4}"
SESSION="gsv-repro"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/repro_outputs_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}"

cleanup() {
  echo "[reproduce] Releasing Colab session '${SESSION}'..."
  colab stop -s "${SESSION}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

echo "[1/5] Creating Colab ${GPU_TYPE} session '${SESSION}'..."
colab new -s "${SESSION}" --gpu "${GPU_TYPE}"

echo "[2/5] Uploading fixed 5-min AISHELL-3 SSB0005 dataset..."
colab upload -s "${SESSION}" "${SCRIPT_DIR}/aishell3_SSB0005_5min.zip" /content/aishell3_SSB0005_5min.zip

echo "[3/5] Running full preprocess + S2/S1 finetune + Paraformer-zh eval..."
colab exec -s "${SESSION}" --timeout 0 -f "${SCRIPT_DIR}/run_week2_reproduce.py"

echo "[4/5] Downloading results_bundle.zip and weights_bundle.zip to ${OUT_DIR}..."
colab download -s "${SESSION}" /content/outputs/results_bundle.zip "${OUT_DIR}/results_bundle.zip"
colab download -s "${SESSION}" /content/outputs/weights_bundle.zip "${OUT_DIR}/weights_bundle.zip"

echo "[5/5] Extracting bundles..."
unzip -q -o "${OUT_DIR}/results_bundle.zip" -d "${OUT_DIR}"
unzip -q -o "${OUT_DIR}/weights_bundle.zip" -d "${OUT_DIR}"

echo "=== REPRODUCTION COMPLETE ==="
echo "Outputs saved to: ${OUT_DIR}"
ls -lh "${OUT_DIR}"
