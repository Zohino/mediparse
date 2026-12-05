#!/bin/bash
#PBS -N mediparse-translation-pilot
#PBS -l select=1:ncpus=8:mem=128gb:ngpus=1:gpu_mem=80gb:gpu_cap=compute_80:scratch_ssd=200gb
# 2 471 částí varianty input za 4 459 s na H100 (D47), RTX PRO 6000 ~1,6× pomalejší (D46) ≈ 2 h + stažení vah a studený start.
#PBS -l walltime=06:00:00
# Vzorek v nastavení plného běhu (translate_plan) pro diagnostiku vad překladu (S61f).
# Spouští jen uživatel, z kořene hlavního checkoutu:
# pixi run --frozen mediparse-translation-sample        # jen když chybí resources/mimic/translation/pilot/en.parquet
# pixi run --frozen python translation/prepare.py --source resources/mimic/translation/pilot/en.parquet --workdir resources/mimic/translation/pilot/full --output-beyond-window
# pixi run --frozen bash scripts/metacentrum-submit.sh translation-pilot-full translation/pilot-job.sh resources/mimic/translation/pilot/full/requests.jsonl
# pixi run --frozen bash scripts/metacentrum-fetch.sh translation-pilot-full resources/mimic/translation/pilot/full
# pixi run --frozen mediparse-translation-pilot translation_full resources/mimic/translation/pilot/full --source resources/mimic/translation/pilot/en.parquet
# Výstup prepare.py do chatu ani PR nekopírujte.
# Při neúplném součtu nebo jiné kartě (agregátor vyžaduje jednu kartu) odpovězte při fetch na smazání a,
# smažte lokálně outputs.jsonl, runs.jsonl a batches.jsonl a odešlete znovu; requests.jsonl ponechte.
set -euo pipefail

# shellcheck source=translation/job-env.sh
source "$PBS_O_WORKDIR/repo/translation/job-env.sh"
pilot=$repo/resources/mimic/translation/pilot/full
download_weights "$pilot/requests.jsonl"
translate_plan "$pilot"
