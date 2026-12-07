#!/bin/bash
# Trénink a evaluace řádků matice × foldů nad MIMIC na MetaCentru (S40e); inference běží lokálně.
# Z kořene hlavního checkoutu (uživatel, ne agent):
#   pixi run --frozen bash scripts/metacentrum-submit.sh experiment scripts/metacentrum-experiment-job.sh \
#       resources/mimic/cohort.parquet resources/mimic/splits.parquet resources/mimic/lemmas-en.parquet
#   pixi run --frozen bash scripts/metacentrum-fetch.sh experiment results/experiment resources/mimic logs/experiment
#PBS -N mediparse-experiment
# Wheel torch cu130 má kernely od sm_75 a potřebuje ovladač CUDA 13;
# požadujeme stejnou minimální architekturu jako překladové úlohy.
#PBS -l select=1:ncpus=40:mem=256gb:ngpus=1:gpu_mem=16gb:gpu_cap=compute_80:scratch_ssd=100gb
#PBS -l walltime=96:00:00
set -euo pipefail
# shellcheck source=scripts/metacentrum-job-env.sh
source "${PBS_O_WORKDIR:?úloha se odesílá přes scripts/metacentrum-submit.sh}/repo/scripts/metacentrum-job-env.sh"
mkdir -p "$PBS_O_WORKDIR/logs"
log="$PBS_O_WORKDIR/logs/experiment.log"

# Notifikace na telefon jen se stavem úlohy, bez dat; téma leží mimo repo v $PBS_O_WORKDIR/ntfy-topic.
notify() {
    [[ -s $PBS_O_WORKDIR/ntfy-topic ]] || return 0
    curl -s -m 20 -H "Title: mediparse experiment" -d "$1" "https://ntfy.sh/$(cat "$PBS_O_WORKDIR/ntfy-topic")" >/dev/null || true
}
# Log se při opakovaném odeslání připisuje, počet proto zahrnuje i dřívější odeslání.
# Trap nahrazuje sdílený úklid, proto clean_scratch volá i po notifikaci.
trap 'notify "Úloha skončila (exit $?, hotových jobů včetně dřívějších odeslání: $(/usr/bin/grep -sc "Finished jobid" "$log" || true)), podívej se na charon."; [[ ${PBS_ENVIRONMENT:-} == PBS_BATCH ]] && clean_scratch' EXIT
trap 'notify "Úloha dostala TERM (walltime?), podívej se na charon."; exit 143' TERM

cd "$repo"
nvidia-smi || true
git log -1 --oneline
notify "Úloha začala na $(hostname)."

# --cores a --resources odpovídají select; 16 GB zůstává Snakemaku a page cache.
# --allowed-rules má nargs="+": cíl stojí před ní, jinak by se stal jménem pravidla.
# Chybějící nahraný vstup pak skončí chybou místo stahování MIMIC.
# Obnova po pádu: stejné odeslání dopočítá jen chybějící joby.
# command obejde klíčové slovo bashe time (neumí -v) a najde GNU time v PATH.
command time -v -o "$PBS_O_WORKDIR/logs/experiment.time" \
    pixi run --frozen -e gpu snakemake \
    results/experiment/runs.parquet \
    --config mode=mimic \
    --cores 40 \
    --resources gpu=1 mem_mb=240000 \
    --rerun-incomplete \
    --keep-going \
    --allowed-rules train_model evaluate_model run_table \
    >>"$log" 2>&1
