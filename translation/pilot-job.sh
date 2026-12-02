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

repo=$PBS_O_WORKDIR/repo
cache=${SCRATCHDIR:?SCRATCHDIR není nastavené}
if [[ ${PBS_ENVIRONMENT:-} == PBS_BATCH ]]; then
    trap 'clean_scratch' EXIT TERM
fi
export PATH="$PBS_O_WORKDIR/bin:$PATH"
export HF_HOME="$cache/huggingface"
export PIXI_HOME="$cache/pixi-home"
export PIXI_CACHE_DIR="$cache/pixi"
mkdir -p "$PIXI_HOME"
printf 'detached-environments = "%s"\n' "$cache/envs" >"$PIXI_HOME/config.toml"
# HOME uzlu je jiné úložiště; token zůstal v adresáři z návodu s21c.
HF_TOKEN=$(<"$PBS_O_WORKDIR/../mediparse-translation/.hf_token")
export HF_TOKEN
pilot=$repo/resources/mimic/translation/window
umask 077
nvidia-smi

read -r model revision < <(pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python -c 'import json, sys; plan = json.load(open(sys.argv[1])); print(plan["model"], plan["revision"])' "$pilot/total/requests.json")
# Po stažení vah měří load_seconds obou variant jen načtení modelu.
time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate hf download "$model" --revision "$revision"
for variant in total input; do
    time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python "$repo/translation/translate.py" --workdir "$pilot/$variant" --batch 256
done
