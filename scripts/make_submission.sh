#!/usr/bin/env bash
# Build the single submission zip the brief asks for: the report, the
# dataset, the Python code and the notebooks, plus results/.
#
# The zip is made from the committed tree (git archive HEAD), so it matches
# the repository exactly, except that the three notebooks are executed in
# order so they carry their outputs: the repository stores them stripped by
# nbstripout. Executing them only reads committed files and redraws the
# same figures; the test set is not scored again.
#
# Usage, from anywhere inside the repository, with a clean working tree:
#   scripts/make_submission.sh path/to/report.pdf [output.zip]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: $0 path/to/report.(pdf|docx) [output.zip]" >&2
    exit 1
fi
report=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
root=$(git rev-parse --show-toplevel)
output=${2:-$root/cs3am_bankruptcy_submission.zip}

if [ -n "$(git -C "$root" status --porcelain)" ]; then
    echo "commit or stash your changes first: the zip is built from HEAD" >&2
    exit 1
fi

jupyter="$root/.venv/bin/jupyter"
[ -x "$jupyter" ] || jupyter=jupyter

stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
folder="$stage/cs3am_bankruptcy"
mkdir "$folder"
git -C "$root" archive HEAD | tar -x -C "$folder"

# torch and xgboost need one OpenMP thread in one process (README).
export OMP_NUM_THREADS=1 MPLBACKEND=Agg
for notebook in 01_eda 02_models 03_results; do
    "$jupyter" nbconvert --to notebook --execute --inplace \
        "$folder/notebooks/$notebook.ipynb"
done

cp "$report" "$folder/"
rm -f "$output"
(cd "$stage" && zip -qr "$output" cs3am_bankruptcy)
echo "wrote $output ($(du -h "$output" | cut -f1)), commit $(git -C "$root" rev-parse --short HEAD)"
