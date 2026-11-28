#!/bin/bash
#PBS -N mediparse-translation-pilot
#PBS -l select=1:ncpus=8:mem=128gb:ngpus=1:gpu_mem=80gb:gpu_cap=compute_80:scratch_ssd=200gb
#PBS -l walltime=24:00:00
# S21c: ~2,9 s na požadavek při dávce 25 znamená ~6 h pro 7 259 částí;
# další čas potřebuje b256, stažení vah a delší reálné části.
# Spouští jen uživatel, z kořene hlavního checkoutu:
# pixi run --frozen mediparse-translation-sample --parquet resources/mimic/parquet --out resources/mimic/translation/pilot/en
# pixi run --frozen python translation/prepare.py --source resources/mimic/translation/pilot/en --workdir resources/mimic/translation/pilot
# Výstup prepare.py do chatu ani PR nekopírujte. Orákulum zkontrolujte přes počty:
# pixi run --frozen jq '.requests | length' resources/mimic/translation/pilot/requests.json  # 7259
# pixi run --frozen jq '[.requests[] | select(.id != .note_id) | .note_id] | unique | length' resources/mimic/translation/pilot/requests.json  # 998
# pixi run --frozen bash scripts/metacentrum-submit.sh translation-pilot translation/pilot-job.sh resources/mimic/translation/pilot/requests.json
# Odesílejte až po merge, nebo s REV=origin/s50a-nastroje-pilotu-prekladu před příkazem;
# klon na uzlu musí znát --batch.
# pixi run --frozen bash scripts/metacentrum-fetch.sh translation-pilot resources/mimic/translation/pilot
# pixi run --frozen mediparse-translation-pilot --workdirs resources/mimic/translation/pilot/b25 resources/mimic/translation/pilot/b256 --out results/pilot/translation_pilot.parquet --manifest results/pilot/translation_pilot_manifest.json
# Oba řádky musí mít notes = 1000 a parts = 7259.
# Odmítne-li agregátor pilot kvůli různé kartě, smažte b25 i b256 a odešlete úlohu znovu.
# Odmítne-li adresář kvůli součtu požadavků (přerušení mezi zápisem výstupů a dávky),
# smažte jen ten adresář.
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
pilot=$repo/resources/mimic/translation/pilot
umask 077
nvidia-smi

model=$(pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python -c 'import json, sys; print(json.load(open(sys.argv[1]))["model"])' "$pilot/requests.json")
revision=$(pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python -c 'import json, sys; print(json.load(open(sys.argv[1]))["revision"])' "$pilot/requests.json")
# Po stažení vah měří load_seconds obou dávek jen načtení modelu.
time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate hf download "$model" --revision "$revision"
# Obě dávky běží ve stejné úloze, aby srovnání používalo tutéž kartu.
# load_seconds prvního běhu úlohy zahrnuje kompilaci vLLM, druhý ji čte z cache;
# mezi dávkami se srovnává translate_seconds, ne load_seconds.
for batch in 25 256; do
    mkdir -p "$pilot/b$batch"
    cp "$pilot/requests.json" "$pilot/b$batch/"
    time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python "$repo/translation/translate.py" --workdir "$pilot/b$batch" --batch "$batch"
done
