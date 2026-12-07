#!/usr/bin/env bash
# Run the speed benchmark on a GPU while logging the GPU's power, utilization, temperature
# and clock speed to a CSV, then summarize the log.
#
# Usage:  ./scripts/gpu_benchmark.sh            (needs weights/unet_bsds.pt and an NVIDIA GPU)
#         INTERVAL_MS=100 ./scripts/gpu_benchmark.sh
set -euo pipefail
cd "$(dirname "$0")/.."

INTERVAL_MS=${INTERVAL_MS:-200}
OUT=results
LOG="$OUT/gpu_log.csv"
mkdir -p "$OUT"

command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found: this script needs an NVIDIA GPU." >&2; exit 1; }
[[ -f weights/unet_bsds.pt ]] || { echo "No weights/unet_bsds.pt yet. Train first: python -m edgebench.run" >&2; exit 1; }

echo "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)"
echo "Logging every ${INTERVAL_MS} ms to $LOG"

# Log in the background; stop the logger however the script exits.
nvidia-smi --query-gpu=timestamp,power.draw,utilization.gpu,temperature.gpu,clocks.sm,memory.used \
           --format=csv,nounits -lms "$INTERVAL_MS" > "$LOG" &
LOGGER=$!
trap 'kill $LOGGER 2>/dev/null || true' EXIT

start=$(date +%s)
python -m edgebench.run --skip-train --out "$OUT"
kill $LOGGER 2>/dev/null || true
wait $LOGGER 2>/dev/null || true
elapsed=$(( $(date +%s) - start ))

# Columns: 1 timestamp, 2 power W, 3 util %, 4 temp C, 5 SM clock MHz, 6 memory MiB
awk -F', ' -v secs="$elapsed" 'NR > 1 && $2 + 0 > 0 {
    n++; p += $2; if ($2 > pmax) pmax = $2; u += $3
    if ($4 > tmax) tmax = $4; if ($5 > cmax) cmax = $5; if ($6 > mmax) mmax = $6
} END {
    if (!n) { print "No GPU samples logged."; exit }
    printf "\nGPU during the run (%d samples over %d s)\n", n, secs
    printf "  power      avg %.1f W, peak %.1f W\n", p / n, pmax
    printf "  energy     about %.1f kJ\n", p / n * secs / 1000
    printf "  utilization avg %.0f%%\n", u / n
    printf "  temperature peak %d C\n", tmax
    printf "  SM clock    peak %d MHz\n", cmax
    printf "  memory      peak %d MiB\n", mmax
}' "$LOG"
