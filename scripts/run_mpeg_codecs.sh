#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMC3="${ROOT_DIR}/third_party/mpeg-pcc-tmc13/build/tmc3/tmc3"
VPCC_ENC="${ROOT_DIR}/third_party/mpeg-pcc-tmc2/bin/PccAppEncoder"
VPCC_DEC="${ROOT_DIR}/third_party/mpeg-pcc-tmc2/bin/PccAppDecoder"
VPCC_CFG_DIR="${ROOT_DIR}/third_party/mpeg-pcc-tmc2/cfg/"
PC_ERROR="${ROOT_DIR}/third_party/mpeg-pcc-dmetric/build/Release/pc_error"

OUT_CSV="${ROOT_DIR}/results/mpeg_metrics.csv"
TMP_ROWS_DIR="${ROOT_DIR}/results/.mpeg_rows_tmp"
JOBS="${JOBS:-2}"
THREADS_PER_JOB="${THREADS_PER_JOB:-8}"

mkdir -p "${ROOT_DIR}/data/degraded/gpcc" "${ROOT_DIR}/data/degraded/vpcc" "${ROOT_DIR}/results"
rm -rf "$TMP_ROWS_DIR" && mkdir -p "$TMP_ROWS_DIR"

if [ -n "${SCENES:-}" ]; then
  read -r -a SCENES <<< "$SCENES"
else
  SCENES=(
    "loot_vox10_1200"
    "redandblack_vox10_1550"
    "soldier_vox10_0690"
    "longdress_vox10_1300"
    "BlueSquat_UVG_vox10_25_0_250_0100"
  )
fi

TIERS=(
  "T1|0.875|22|16|22|2"
  "T2|0.5|34|24|32|4"
  "T3|0.25|46|32|42|4"
)

parse_pc_error() {
  local log_out
  log_out=$("$PC_ERROR" -a "$1" -b "$2" --color=1 --resolution=1023 --nbThreads="$THREADS_PER_JOB")
  local d1 d2 y u v
  d1=$(echo "$log_out" | awk '/mseF,PSNR \(p2point\):/ {print $3}')
  d2=$(echo "$log_out" | awk '/mseF,PSNR \(p2plane\):/ {print $3}')
  y=$(echo "$log_out"  | awk '/c\[0\],PSNRF/ {print $3}')
  u=$(echo "$log_out"  | awk '/c\[1\],PSNRF/ {print $3}')
  v=$(echo "$log_out"  | awk '/c\[2\],PSNRF/ {print $3}')
  echo "${d1:-NaN},${d2:-NaN},${y:-NaN},${u:-NaN},${v:-NaN}"
}

run_one_pair() {
  local idx="$1"
  local scene="$2"
  local tier_spec="$3"
  IFS='|' read -r tier pos_scale gpcc_qp v_gqp v_aqp v_occ <<< "$tier_spec"

  local in_ply="${ROOT_DIR}/data/canonical_frames/${scene}.ply"
  local ref_norm="${ROOT_DIR}/data/canonical_normals/${scene}.ply"
  local num_pts
  num_pts=$(awk '/element vertex/ {print $3; exit}' "$in_ply")

  # 1. G-PCC (tmc13)
  local gpcc_rel="data/degraded/gpcc/${scene}_${tier}_rec.ply"
  local gpcc_bin="${ROOT_DIR}/data/degraded/gpcc/${scene}_${tier}.bin"
  local gpcc_rec="${ROOT_DIR}/${gpcc_rel}"
  echo "[G-PCC] $scene $tier..."
  local t0 t1 t2 t3 enc_sec dec_sec bytes bpp metrics
  t0=$(date +%s.%N)
  "$TMC3" --mode=0 --uncompressedDataPath="$in_ply" --compressedStreamPath="$gpcc_bin"     --reconstructedDataPath="$gpcc_rec" --positionQuantizationScale="$pos_scale"     --attribute=color --qp="$gpcc_qp" > /dev/null
  t1=$(date +%s.%N)
  enc_sec=$(awk "BEGIN {printf \"%.4f\", $t1 - $t0}")

  t2=$(date +%s.%N)
  "$TMC3" --mode=1 --compressedStreamPath="$gpcc_bin" --reconstructedDataPath="$gpcc_rec" > /dev/null
  t3=$(date +%s.%N)
  dec_sec=$(awk "BEGIN {printf \"%.4f\", $t3 - $t2}")

  bytes=$(stat -c%s "$gpcc_bin")
  bpp=$(awk "BEGIN {printf \"%.6f\", ($bytes * 8.0) / $num_pts}")
  metrics=$(parse_pc_error "$ref_norm" "$gpcc_rec")
  printf "%s,G-PCC,%s,%s,%s,%s,%s,%s,%s\n"     "$scene" "$tier" "$bytes" "$bpp" "$enc_sec" "$dec_sec" "$metrics" "$gpcc_rel"     > "${TMP_ROWS_DIR}/$(printf '%03d' "$idx")_gpcc.csv"

  # 2. V-PCC (tmc2) in isolated /tmp directory with 16-bit internal YUV->RGB conversion
  local vpcc_rel="data/degraded/vpcc/${scene}_${tier}_rec.ply"
  local vpcc_bin="${ROOT_DIR}/data/degraded/vpcc/${scene}_${tier}.bin"
  local vpcc_rec="${ROOT_DIR}/${vpcc_rel}"
  local work_dir="/tmp/vpcc_work_${scene}_${tier}_$$"
  echo "[V-PCC] $scene $tier..."
  rm -rf "$work_dir" && mkdir -p "$work_dir"
  (
    cd "$work_dir"
    t0=$(date +%s.%N)
    "$VPCC_ENC"       --configurationFolder="$VPCC_CFG_DIR"       -c "${VPCC_CFG_DIR}common/ctc-common.cfg"       -c "${VPCC_CFG_DIR}condition/ctc-all-intra.cfg"       --uncompressedDataPath="$in_ply"       --compressedStreamPath="$vpcc_bin"       --reconstructedDataPath="${work_dir}/enc.ply"       --startFrameNumber=0 --frameCount=1       --geometryQP="$v_gqp" --attributeQP="$v_aqp" --occupancyPrecision="$v_occ"       --absoluteD1=1 --absoluteT1=1       --nbThread="$THREADS_PER_JOB"       --colorTransform=1       --colorSpaceConversionPath="" > "${work_dir}/enc.log" 2>&1 || { cat "${work_dir}/enc.log"; exit 1; }
    t1=$(date +%s.%N)
    enc_sec=$(awk "BEGIN {printf \"%.4f\", $t1 - $t0}")

    t2=$(date +%s.%N)
    "$VPCC_DEC"       --compressedStreamPath="$vpcc_bin"       --reconstructedDataPath="$vpcc_rec"       --startFrameNumber=0       --nbThread="$THREADS_PER_JOB"       --colorSpaceConversionPath=""       --inverseColorSpaceConversionConfig="${VPCC_CFG_DIR}hdrconvert/yuv420toyuv444_16bit.cfg" > "${work_dir}/dec.log" 2>&1 || true
    t3=$(date +%s.%N)
    dec_sec=$(awk "BEGIN {printf \"%.4f\", $t3 - $t2}")

    bytes=$(stat -c%s "$vpcc_bin")
    bpp=$(awk "BEGIN {printf \"%.6f\", ($bytes * 8.0) / $num_pts}")
    metrics=$(parse_pc_error "$ref_norm" "$vpcc_rec")
    printf "%s,V-PCC,%s,%s,%s,%s,%s,%s,%s\n"       "$scene" "$tier" "$bytes" "$bpp" "$enc_sec" "$dec_sec" "$metrics" "$vpcc_rel"       > "${TMP_ROWS_DIR}/$(printf '%03d' "$idx")_vpcc.csv"
  )
  rm -rf "$work_dir"
}

idx=0
for scene in "${SCENES[@]}"; do
  for tier_spec in "${TIERS[@]}"; do
    idx=$((idx + 1))
    run_one_pair "$idx" "$scene" "$tier_spec" &
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do
      sleep 0.5
    done
  done
done
wait

echo "scene,codec,tier,bytes,bpp,enc_sec,dec_sec,d1_psnr,d2_psnr,y_psnr,u_psnr,v_psnr,rec_ply" > "$OUT_CSV"
cat "${TMP_ROWS_DIR}"/*.csv >> "$OUT_CSV"
rm -rf "$TMP_ROWS_DIR"
echo "Done! All $(($(wc -l < "$OUT_CSV") - 1)) MPEG rows saved to $OUT_CSV"
