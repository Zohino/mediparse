#!/bin/bash
# Přetrénování a evaluace čtyř řádků klasiky × pěti foldů na MetaCentru (S88g).
# Z kořene hlavního checkoutu (uživatel, ne agent):
#   pixi run --frozen bash scripts/metacentrum-submit.sh experiment-classical scripts/metacentrum-experiment-job.sh \
#       resources/mimic/cohort.parquet resources/mimic/splits.parquet resources/mimic/lemmas-en.parquet
# Před stažením lokálně odstraň staré modely klasiky; rsync staré soubory nemaže.
#   rm -r resources/mimic/model-en-classical*-fold-*
#   pixi run --frozen bash scripts/metacentrum-fetch.sh experiment-classical results/experiment resources/mimic logs/experiment
#PBS -N mediparse-experiment
#PBS -l select=1:ncpus=4:mem=128gb:scratch_ssd=100gb
#PBS -l walltime=24:00:00
set -euo pipefail
# shellcheck source=scripts/metacentrum-job-env.sh
source "${PBS_O_WORKDIR:?úloha se odesílá přes scripts/metacentrum-submit.sh}/repo/scripts/metacentrum-job-env.sh"
mkdir -p "$PBS_O_WORKDIR/logs"
log="$PBS_O_WORKDIR/logs/experiment.log"

# Log se při opakovaném odeslání připisuje, počet proto zahrnuje i dřívější odeslání.
# Trap nahrazuje sdílený úklid, proto clean_scratch volá i po notifikaci.
trap 'notify "Úloha skončila (exit $?, hotových jobů včetně dřívějších odeslání: $(/usr/bin/grep -sc "Finished jobid" "$log" || true)), podívej se na charon."; [[ ${PBS_ENVIRONMENT:-} == PBS_BATCH ]] && clean_scratch' EXIT
trap notify_term TERM

start_job

# --cores a --resources respektují select; paměťová rezerva patří Snakemaku a page cache.
# --allowed-rules má nargs="+": cíl stojí před ní, jinak by se stal jménem pravidla.
# Chybějící nahraný vstup pak skončí chybou místo stahování MIMIC.
# Obnova po pádu: stejné odeslání dopočítá jen chybějící joby.
# command obejde klíčové slovo bashe time (neumí -v) a najde GNU time v PATH.
command time -v -o "$PBS_O_WORKDIR/logs/experiment.time" \
    pixi run --frozen snakemake \
    results/experiment/en-classical/metrics.parquet \
    results/experiment/en-classical-strip/metrics.parquet \
    results/experiment/en-classical-nonorm/metrics.parquet \
    results/experiment/en-classical-novariants/metrics.parquet \
    --config mode=mimic \
    --cores 4 \
    --resources mem_mb=110000 \
    --rerun-incomplete \
    --keep-going \
    --allowed-rules train_model evaluate_model \
    >>"$log" 2>&1
