#!/bin/bash
#PBS -N mediparse-translate
#PBS -q gpu
#PBS -l select=1:ncpus=8:mem=128gb:ngpus=1:gpu_mem=80gb:gpu_cap=compute_80:scratch_ssd=200gb
#PBS -l walltime=48:00:00
# Spouští jen uživatel z kořene hlavního checkoutu (zdroj EN a N určí S61):
# pixi run --frozen python translation/prepare.py --source <adresář EN zpráv kohorty> --workdir resources/mimic/translation/cohort --output-beyond-window
# SHARDS=<N> pixi run --frozen bash scripts/metacentrum-submit.sh translation-cohort translation/translate-job.sh resources/mimic/translation/cohort/requests.json
# Opakované odeslání jednoho shardu bez nového nahrávání plánu:
# ssh charon 'cd mediparse-<běh> && qsub -v SHARD=<i>,SHARDS=<N> job.sh | tee -a job.id' # N stejné jako při prvním odeslání
# pixi run --frozen bash scripts/metacentrum-fetch.sh translation-cohort resources/mimic/translation/cohort
# pixi run --frozen python translation/collect.py --workdir resources/mimic/translation/cohort --source <adresář EN zpráv kohorty> --target <adresář CS zpráv kohorty>
# Výstup prepare.py do chatu ani PR nekopírujte.
: "${SHARD:?}" "${SHARDS:?}"
set -euo pipefail

# shellcheck source=translation/job-env.sh
source "$PBS_O_WORKDIR/repo/translation/job-env.sh"
download_weights "$repo/resources/mimic/translation/cohort/requests.json"
# Průběžné plnění: rychlejší než pevné dávky při srovnatelné kvalitě (results/pilot/translation_filling.parquet, ADR D48).
time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python "$repo/translation/translate.py" --workdir "$repo/resources/mimic/translation/cohort" --shard "$SHARD" --shards "$SHARDS" --batch 256 --fill continuous
