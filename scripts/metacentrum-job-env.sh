# shellcheck shell=bash
# Proměnnou čtou úlohy, které tento soubor načítají přes source.
# shellcheck disable=SC2034
repo=$PBS_O_WORKDIR/repo
cache=${SCRATCHDIR:?SCRATCHDIR není nastavené}
if [[ ${PBS_ENVIRONMENT:-} == PBS_BATCH ]]; then
    trap 'clean_scratch' EXIT TERM
fi
export PATH="$PBS_O_WORKDIR/bin:$PATH"
export PIXI_HOME="$cache/pixi-home"
export PIXI_CACHE_DIR="$cache/pixi"
mkdir -p "$PIXI_HOME"
printf 'detached-environments = "%s"\n' "$cache/envs" >"$PIXI_HOME/config.toml"
umask 077
