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

# Notifikace na telefon jen se stavem úlohy, bez dat; téma leží mimo repo v $PBS_O_WORKDIR/ntfy-topic.
notify() {
    [[ -s $PBS_O_WORKDIR/ntfy-topic ]] || return 0
    curl -s -m 20 -H "Title: ${PBS_JOBNAME:-mediparse}" -d "$1" "https://ntfy.sh/$(cat "$PBS_O_WORKDIR/ntfy-topic")" >/dev/null || true
}

start_job() {
    cd "$repo" || return
    nvidia-smi || true
    git log -1 --oneline
    notify "Úloha začala na $(hostname)."
}

notify_term() {
    notify "Úloha dostala TERM (walltime?), podívej se na charon."
    exit 143
}
