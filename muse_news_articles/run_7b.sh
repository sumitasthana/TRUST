#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-/workspace/.cache/huggingface}"
export HF_HUB_DISABLE_PROGRESS_BARS=1
smoke=${SMOKE:-0}
root=/workspace/ou/muse2
seeds=(1 2)
flags=()
if [[ "$smoke" == 1 ]]; then
  root=/workspace/ou_smoke/muse2
  seeds=(1)
  flags=(--smoke)
fi
mkdir -p "$root/runs"
run=$(mktemp -d "$root/runs/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Detailed logs and reports: $run"
exec 3>&1
export MUSE_PROGRESS_FD=3
export MUSE_RUN_STARTED="$(date +%s)"
export MUSE_RUN_SEEDS="${seeds[*]}"
export MUSE_STUDENT_TIMES="$run/student_seconds.txt"
TZ=America/New_York date -d "@$MUSE_RUN_STARTED" '+Run started %Y-%m-%d %H:%M %Z | ETA pending' | tee "$run/start.txt"
stage_log="$run/setup.log"
trap 'status=$?; if (( status != 0 )); then echo "Run stopped (exit $status). See $stage_log" >&2; fi' EXIT
echo "Preparing dependencies..."
python -m pip install -q "transformers==5.22.2" datasets accelerate safetensors scipy huggingface_hub bitsandbytes tqdm >"$stage_log" 2>&1
for seed in "${seeds[@]}"; do
  stage_log="$run/seed${seed}.log"
  python -u muse2.py --worker 1 --seed "$seed" "${flags[@]}" >"$stage_log" 2>&1
  python report_gap.py "$root/res_w1.jsonl" --seeds "$seed" "${flags[@]}" >>"$stage_log" 2>&1
done
stage_log="$run/report.log"
python report_gap.py "$root/res_w1.jsonl" --seeds "${seeds[@]}" "${flags[@]}" --csv "$run/gaps.csv" >"$run/gaps.txt" 2>"$stage_log"
cat "$run/gaps.txt"
if [[ "$smoke" == 1 ]]; then
  echo SMOKE_OK
else
  cp "$run/gaps.txt" gaps.txt
fi
