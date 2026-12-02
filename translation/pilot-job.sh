#!/bin/bash
#PBS -N mediparse-translation-window
#PBS -l select=1:ncpus=8:mem=128gb:ngpus=1:gpu_mem=80gb:gpu_cap=compute_80:scratch_ssd=200gb
# 8 111 částí × 0,74 s ≈ 1,7 h na variantu (D46) + stažení vah a studený start; varianta input má delší sekvence.
#PBS -l walltime=12:00:00
# Spouští jen uživatel, z kořene hlavního checkoutu:
# pixi run --frozen mediparse-translation-sample        # jen když chybí resources/mimic/translation/pilot/en
# pixi run --frozen python translation/prepare.py --source resources/mimic/translation/pilot/en --workdir resources/mimic/translation/window/total
# pixi run --frozen python translation/prepare.py --source resources/mimic/translation/pilot/en --workdir resources/mimic/translation/window/input --output-beyond-window
# pixi run --frozen bash scripts/metacentrum-submit.sh translation-window translation/pilot-job.sh resources/mimic/translation/window/total/requests.json resources/mimic/translation/window/input/requests.json
# pixi run --frozen bash scripts/metacentrum-fetch.sh translation-window resources/mimic/translation/window
# pixi run --frozen mediparse-translation-pilot translation_window resources/mimic/translation/window/total resources/mimic/translation/window/input --source resources/mimic/translation/pilot/en
# Výstup prepare.py do chatu ani PR nekopírujte.
# Obě varianty běží v jedné úloze kvůli téže kartě.
# Srovnává se translate_seconds, ne load_seconds: první běh kompiluje vLLM,
# druhý čte kompilaci z cache.
# Při jiné kartě smažte outputs.jsonl, runs.jsonl a batches.jsonl obou variant a odešlete znovu; requests.json ponechte.
# Při neúplném součtu smažte jen tyto tři soubory dotčené varianty; requests.json ponechte.
set -euo pipefail

# shellcheck source=translation/job-env.sh
source "$PBS_O_WORKDIR/repo/translation/job-env.sh"
pilot=$repo/resources/mimic/translation/window
download_weights "$pilot/total/requests.json"
for variant in total input; do
    time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python "$repo/translation/translate.py" --workdir "$pilot/$variant" --batch 256
done
