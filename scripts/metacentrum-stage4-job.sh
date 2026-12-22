#!/bin/bash
# Předkolo transformerů na MetaCentru; z kořene checkoutu spouští jen uživatel:
#   pixi run --frozen bash scripts/metacentrum-submit.sh stage4-1gpu scripts/metacentrum-stage4-job.sh \
#       resources/mimic/cohort.parquet resources/mimic/splits.parquet
#   pixi run --frozen bash scripts/metacentrum-fetch.sh stage4-1gpu results/screening/transformers_trials.parquet \
#       results/screening/transformers_trials_manifest.json resources/mimic/screening/transformers_trial_predictions.parquet
# Logy jsou mimo repo, proto se stahují přímo:
#   scp charon:mediparse-stage4-1gpu/logs/stage4.time charon:mediparse-stage4-1gpu/logs/stage4-gpus.csv /tmp/
#PBS -N mediparse-stage4
# bf16 potřebuje compute capability 8.0; pokus drží modely všech foldů na GPU, proto 40 GB.
# Pilot vytížil jedno jádro a 8 GB RAM, proto malé nároky na CPU a RAM.
#PBS -l select=1:ncpus=2:mem=32gb:ngpus=1:gpu_mem=40gb:gpu_cap=compute_80:scratch_ssd=100gb
#PBS -l walltime=336:00:00
set -euo pipefail
# shellcheck source=scripts/metacentrum-job-env.sh
source "${PBS_O_WORKDIR:?úloha se odesílá přes scripts/metacentrum-submit.sh}/repo/scripts/metacentrum-job-env.sh"
# Váhy enkodérů přežijí opakované odeslání, proto mimo scratch.
export HF_HOME="$PBS_O_WORKDIR/hf-cache"
mkdir -p "$PBS_O_WORKDIR/logs"
log="$PBS_O_WORKDIR/logs/stage4.log"
monitor=""

# Počet COMPLETE zahrnuje i dřívější odeslání, protože log se připisuje.
# Trap nahrazuje sdílený úklid a ukončí monitor i při předčasném konci nástroje.
finish() {
    local status=$?
    notify "Úloha skončila (exit $status, COMPLETE včetně dřívějších odeslání: $(/usr/bin/grep -sc "COMPLETE" "$log" || true)), podívej se na charon."
    {
        kill "$monitor"
        wait "$monitor"
    } 2>/dev/null || true
    [[ ${PBS_ENVIRONMENT:-} != PBS_BATCH ]] || clean_scratch
}
trap finish EXIT
trap notify_term TERM

start_job
(
    # Ukončení monitoru musí ukončit i čekající sleep, aby po pádu nezůstal sirotek.
    trap 'kill "$sleeper" 2>/dev/null || true' EXIT
    sleep 1800 &
    sleeper=$!
    wait "$sleeper"
    gpu_log="$PBS_O_WORKDIR/logs/stage4-gpus.csv"
    # Pokusy jsou vlákna jednoho procesu; počet procesů nic neříká, obsazená paměť ano (prázdný kontext < 2 GiB).
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits >"$gpu_log" || true
    occupied=$(awk -F, '$3 > 2048 {count++} END {printf "%d/%d", count, NR}' "$gpu_log")
    notify "GPU s obsazenou pamětí: $occupied"
) &
monitor=$!

# Obnova po pádu: stejné odeslání pokračuje z checkpointu v resources/mimic/screening/.
# command najde GNU time v PATH místo klíčového slova bashe.
command time -v -o "$PBS_O_WORKDIR/logs/stage4.time" \
    pixi run --frozen -e gpu mediparse-stage-tuning transformers >>"$log" 2>&1

# I krátký úspěšný běh počká na diagnostiku, aby CSV a notifikace byly úplné.
wait "$monitor"
monitor=""
