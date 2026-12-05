# shellcheck shell=bash
# Prostředí a volby překladu sdílí pilot i plný překlad, aby pilot měřil totéž nastavení jako plný běh.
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
umask 077
nvidia-smi
# Z logu první úlohy S61 ověří NFS bez local_lock, aby flock platil mezi uzly.
findmnt -no FSTYPE,OPTIONS -T "$repo"

download_weights() {
    local model revision
    read -r model revision < <(head -n 1 "$1" | pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python -c 'import json, sys; header = json.load(sys.stdin); print(header["model"], header["revision"])')
    # Po stažení vah měří load_seconds jen načtení modelu.
    time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate hf download "$model" --revision "$revision"
}

translate_plan() {
    # Průběžné plnění: rychlejší než pevné dávky při srovnatelné kvalitě (results/pilot/translation_filling.parquet, ADR D48).
    time pixi run --manifest-path "$repo/pyproject.toml" --frozen -e translate python "$repo/translation/translate.py" --workdir "$1" "${@:2}" --batch 256 --fill continuous
}
