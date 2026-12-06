#!/usr/bin/env bash
# 第四周参考音频敏感性分析：在 Kaggle GPU T4×2 上运行（不训练）。
# 用法：bash run_ref_kaggle.sh <你的 Kaggle 用户名> [是否做难例集 1/0，默认 1]
# 需要：已安装并登录 kaggle CLI（pip install kaggle；kaggle 设置页生成 API token）。
# 同一个运行包目录（本脚本的上一级）需要放好：
#   run_ref_sensitivity.py、speaker_embedders.py、pretrained_eres2netv2.ckpt、hard30.txt、w4_refs_pack.zip（运行包自带）
#   aishell3_SSB0005_subsets.zip、aishell3_SSB0609_subsets.zip、aishell3_SSB0149_subsets.zip、
#   weights_week3b.zip、weights_week3c.zip（从 Google Drive 下载）
set -uo pipefail
USER_NAME="${1:?请给出 Kaggle 用户名}"
HARD="${2:-1}"
DS="${USER_NAME}/thesis-w4-refs-data"
KERNEL="${USER_NAME}/thesis-w4-refs"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIT="$(cd "${HERE}/.." && pwd)"
STAGE="${KIT}/_kaggle_dataset"
OUT="${KIT}/w4_refs_kaggle_outputs_$(date +%Y%m%d_%H%M%S)"

FILES=(run_ref_sensitivity.py speaker_embedders.py pretrained_eres2netv2.ckpt hard30.txt w4_refs_pack.zip
       aishell3_SSB0005_subsets.zip aishell3_SSB0609_subsets.zip aishell3_SSB0149_subsets.zip weights_week3b.zip weights_week3c.zip)
for f in "${FILES[@]}"; do [ -f "${KIT}/${f}" ] || { echo "缺少 ${KIT}/${f}"; exit 1; }; done

echo "[1/4] 准备数据集目录（硬链接，不占额外空间）..."
rm -rf "${STAGE}"; mkdir -p "${STAGE}"
for f in "${FILES[@]}"; do ln "${KIT}/${f}" "${STAGE}/${f}" 2>/dev/null || cp "${KIT}/${f}" "${STAGE}/${f}"; done
if [ "${HARD}" = "1" ]; then echo '{"hard": true}' > "${STAGE}/ref_config.json"; else echo '{"hard": false}' > "${STAGE}/ref_config.json"; fi
cat > "${STAGE}/dataset-metadata.json" <<JSON
{"title": "thesis-w4-refs-data", "id": "${DS}", "licenses": [{"name": "other"}]}
JSON

echo "[2/4] 上传数据集 ${DS}（约 3.2 GB，首次较慢）..."
if kaggle datasets status "${DS}" >/dev/null 2>&1; then
  kaggle datasets version -p "${STAGE}" -m "update $(date +%F)" || exit 1
else
  kaggle datasets create -p "${STAGE}" || exit 1
fi
echo "  等待 Kaggle 处理数据集 ..."
for i in $(seq 1 120); do
  s=$(kaggle datasets status "${DS}" 2>/dev/null | tail -1); echo "  状态: ${s}"
  echo "${s}" | grep -qi "ready" && break; sleep 30
done

echo "[3/4] 提交 Kaggle 任务 ${KERNEL}（GPU T4×2，A100 约 3 小时的任务在这里约 4~6 小时）..."
PUSH="${KIT}/_kaggle_kernel"; rm -rf "${PUSH}"; mkdir -p "${PUSH}"
cp "${HERE}/kaggle_wrapper.py" "${PUSH}/"
cat > "${PUSH}/kernel-metadata.json" <<JSON
{"id": "${KERNEL}", "title": "thesis-w4-refs", "code_file": "kaggle_wrapper.py", "language": "python", "kernel_type": "script",
 "is_private": true, "enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaTeslaT4",
 "dataset_sources": ["${DS}"], "competition_sources": [], "kernel_sources": []}
JSON
kaggle kernels push -p "${PUSH}" || exit 1

echo "[4/4] 等待运行完成（可关掉终端，之后用下面两条命令查看和下载）："
echo "  kaggle kernels status ${KERNEL}"
echo "  kaggle kernels output ${KERNEL} -p ${OUT}"
while true; do
  s=$(kaggle kernels status "${KERNEL}" 2>/dev/null | tail -1); echo "  $(date +%H:%M) ${s}"
  case "${s}" in *complete*|*error*|*cancel*) break;; esac
  sleep 600
done
mkdir -p "${OUT}"; kaggle kernels output "${KERNEL}" -p "${OUT}"
cat "${OUT}/outputs/stage_status.json" 2>/dev/null
echo; echo "请把 ${OUT} 上传到 Google Drive：MyDrive/GPT-SoVITS-Outputs/w04_ref_sensitivity/"
