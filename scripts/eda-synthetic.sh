#!/usr/bin/env bash
set -euo pipefail

number=${1:-}
prefix=eda-sentinel
root=${PIXI_PROJECT_ROOT:-$(git rev-parse --show-toplevel)}
work=$(mktemp -d)

# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/eda-render.sh"
# shellcheck source=/dev/null
source "$(dirname "${BASH_SOURCE[0]}")/eda-canary.sh"

eda_stage "$root" "$work"
(cd "$root" && snakemake --cores 1 synthetic_mimic)
mediparse-eda-synthetic-tables --root "$root" --out "$work/tables" --prefix "$prefix"

export MEDIPARSE_SCREENING="$root/tests/fixtures/contracts/stage_trials"
export MEDIPARSE_SCREENING_PREDICTIONS="$MEDIPARSE_SCREENING"
export MEDIPARSE_PARQUET="$work/tables"
export MEDIPARSE_EDA_CACHE="$work/eda-cache"
mediparse-eda-provenance --root "$root" --parquet "$MEDIPARSE_PARQUET" --out "$work/provenance.json"
export MEDIPARSE_EDA_PROVENANCE="$work/provenance.json"
mediparse-eda-drug-names --parquet "$MEDIPARSE_PARQUET" --out "$MEDIPARSE_EDA_CACHE" --root "$root"
mediparse-eda-note-features --parquet "$MEDIPARSE_PARQUET" --out "$MEDIPARSE_EDA_CACHE" --root "$root"

mediparse-eda-note-tokens --parquet "$MEDIPARSE_PARQUET" --out "$MEDIPARSE_EDA_CACHE" --root "$root"

eda_render "$work" "$number"

mkdir "$work/pdftext"
while IFS= read -r -d '' pdf; do
    relative=${pdf#"$work"/results/eda/}
    pdftotext "$pdf" "$work/pdftext/${relative//\//_}.txt"
done < <(find "$work/results/eda" -name '*.pdf' -print0)

eda_canary "$work" "$prefix"
echo "Kanárek nic nenašel. PDF: $work/results/eda"
