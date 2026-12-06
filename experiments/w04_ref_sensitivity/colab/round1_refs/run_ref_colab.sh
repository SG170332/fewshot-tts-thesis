#!/usr/bin/env bash
# 第四周：参考音频敏感性分析。不训练，复用第三周 LoRA 权重，每人 3 条随机参考（另加第三周参考 r0）各合成、评测一遍。
# 用法：./run_ref_colab.sh [GPU 类型，默认 A100] [是否做难例集，1/0，默认 1]
# 同目录需要：
#   run_ref_sensitivity.py、speaker_embedders.py、pretrained_eres2netv2.ckpt、w4_refs_pack.zip（运行包自带）
#   aishell3_SSB0005_subsets.zip、aishell3_SSB0609_subsets.zip、aishell3_SSB0149_subsets.zip（Drive: MyDrive/GPT-SoVITS-Data/）
#   weights_week3b.zip（第二轮输出）、weights_week3c.zip（第三轮输出）（Drive: MyDrive/GPT-SoVITS-Outputs/week3_SSB0005_v4_lora/ 下对应文件夹）
#   hard30.txt（做难例集时需要；由 python -m fewshot_tts.data.seedtts 生成，或取第三轮运行包里的同名文件）
set -uo pipefail

GPU_TYPE="${1:-A100}"
HARD="${2:-1}"
SESSION="gsv-w4-refs"
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${DIR}/w4_refs_outputs_$(date +%Y%m%d_%H%M%S)"

NEED=(run_ref_sensitivity.py speaker_embedders.py pretrained_eres2netv2.ckpt w4_refs_pack.zip aishell3_SSB0005_subsets.zip aishell3_SSB0609_subsets.zip aishell3_SSB0149_subsets.zip weights_week3b.zip weights_week3c.zip)
[ "${HARD}" = "1" ] && NEED+=(hard30.txt)
for f in "${NEED[@]}"; do
  if [ ! -f "${DIR}/${f}" ]; then echo "缺少 ${f}"; exit 1; fi
done
mkdir -p "${OUT}"
if [ "${HARD}" = "1" ]; then echo '{"hard": true}' > "${OUT}/ref_config.json"; else echo '{"hard": false}' > "${OUT}/ref_config.json"; fi

cleanup() { echo "[refs] 释放 Colab 会话 '${SESSION}' ..."; colab stop -s "${SESSION}" >/dev/null 2>&1 || true; }
trap cleanup EXIT

echo "[1/5] 创建 Colab ${GPU_TYPE} 会话（难例集: ${HARD}）..."
colab new -s "${SESSION}" --gpu "${GPU_TYPE}" || { echo "创建会话失败"; exit 1; }

echo "[2/5] 上传数据与权重（权重约 2.7 GB，需要一些时间）..."
for f in "${NEED[@]}"; do
  colab upload -s "${SESSION}" "${DIR}/${f}" "/content/${f}" || exit 1
done
colab upload -s "${SESSION}" "${OUT}/ref_config.json" /content/ref_config.json || exit 1

echo "[3/5] 运行（A100 估计约 3.5 小时；不做难例集约 2.5 小时）..."
colab exec -s "${SESSION}" --timeout 0 -f "${DIR}/run_ref_sensitivity.py" 2>&1 | tee "${OUT}/colab_exec.log"
echo "[refs] exec 退出码 = ${PIPESTATUS[0]}"

echo "[4/5] 下载结果 ..."
for f in stage_status.json run_refs.log results_refs.zip; do
  colab download -s "${SESSION}" "/content/outputs/${f}" "${OUT}/${f}" || echo "  （未能下载 ${f}）"
done

echo "[5/5] 完成。各阶段状态："
cat "${OUT}/stage_status.json" 2>/dev/null || echo "（没有 stage_status.json）"
echo
echo "请把 ${OUT} 整个文件夹上传到 Google Drive：MyDrive/GPT-SoVITS-Outputs/w04_ref_sensitivity/"
ls -lh "${OUT}"
