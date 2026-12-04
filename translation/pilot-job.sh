#!/bin/bash
#PBS -N mediparse-translation-filling
#PBS -l select=1:ncpus=8:mem=128gb:ngpus=1:gpu_mem=80gb:gpu_cap=compute_80:scratch_ssd=200gb
# 2 471 částí varianty input za 4 459 s na H100 (D47), RTX PRO 6000 ~1,6× pomalejší (D46) ≈ 2 h na způsob plnění + stažení vah a studený start.
#PBS -l walltime=12:00:00
# Spouští jen uživatel, z kořene hlavního checkoutu:
# pixi run --frozen mediparse-translation-sample        # jen když chybí resources/mimic/translation/pilot/en.parquet
# pixi run --frozen python translation/prepare.py --source resources/mimic/translation/pilot/en.parquet --workdir resources/mimic/translation/filling/fixed --output-beyond-window
# pixi run --frozen python translation/prepare.py --source resources/mimic/translation/pilot/en.parquet --workdir resources/mimic/translation/filling/continuous --output-beyond-window
# pixi run --frozen bash scripts/metacentrum-submit.sh translation-filling translation/pilot-job.sh resources/mimic/translation/filling/fixed/requests.jsonl resources/mimic/translation/filling/continuous/requests.jsonl
# pixi run --frozen bash scripts/metacentrum-fetch.sh translation-filling resources/mimic/translation/filling
# pixi run --frozen mediparse-translation-pilot translation_filling resources/mimic/translation/filling/fixed resources/mimic/translation/filling/continuous --source resources/mimic/translation/pilot/en.parquet
# Výstup prepare.py do chatu ani PR nekopírujte.
# Oba způsoby plnění běží v jedné úloze kvůli téže kartě.
# Srovnává se translate_seconds, ne load_seconds: první běh kompiluje vLLM,
# druhý čte kompilaci z cache.
# Při jiné kartě smažte outputs.jsonl, runs.jsonl a batches.jsonl obou adresářů a odešlete znovu; requests.jsonl ponechte.
# Při neúplném součtu smažte jen tyto tři soubory dotčeného způsobu plnění; requests.jsonl ponechte.
set -euo pipefail

# shellcheck source=translation/job-env.sh
source "$PBS_O_WORKDIR/repo/translation/job-env.sh"
pilot=$repo/resources/mimic/translation/filling
download_weights "$pilot/fixed/requests.jsonl"
for fill in fixed continuous; do
    time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python "$repo/translation/translate.py" --workdir "$pilot/$fill" --batch 256 --fill "$fill"
done
