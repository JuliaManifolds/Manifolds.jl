#!/usr/bin/env bash
# Render selected notebooks with the settings of _quarto.yml, including those
# that are excluded from the project's render list.
#
# Quarto ignores the project config when an excluded file is rendered by name.
# A profile cannot help either: profile arrays are appended to the base render
# list, so the "!notebook.qmd" entry still wins. This script therefore swaps in
# a copy of _quarto.yml whose render list contains only the selected notebooks,
# and restores the original on exit.
#
# Usage: ./render-notebook.sh [notebook.qmd ...] [quarto render options]
#
# Without a notebook, the script shows a menu of the notebooks that _quarto.yml
# excludes from rendering, with an option to render all of them. Everything from
# the first argument that starts with "-" is passed to quarto render.
#
# The selected notebooks are always executed again, even if unchanged. This also
# deletes their stored results in _freeze. Pass "-M freeze:auto" to reuse stored
# results of unchanged notebooks instead.
#
# Set INSPECT=1 to only show what would be rendered.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

config=_quarto.yml
backup=$config.orig
swapped=$config.tmp

die() { echo "error: $*" >&2; exit 1; }

# Print the notebooks that match the "!..." entries of the render list.
skipped_notebooks() {
    local pattern
    sed -n '/^  render:[[:space:]]*$/,/^ \{0,2\}[^[:space:]]/ s/^    - ["'\'']!\(.*\)["'\''][[:space:]]*$/\1/p' "$config" |
        while IFS= read -r pattern; do compgen -G "$pattern" || true; done
}

notebooks=()
while [[ $# -gt 0 && $1 != -* ]]; do
    [[ $1 == *.qmd && -f $1 ]] || die "$1 is not a notebook in $PWD"
    notebooks+=("$1")
    shift
done

if [[ ${#notebooks[@]} -eq 0 ]]; then
    skipped=()
    while IFS= read -r notebook; do skipped+=("$notebook"); done < <(skipped_notebooks)
    [[ ${#skipped[@]} -gt 0 ]] || die "$config does not exclude any existing notebook"
    echo "Select notebook to render (from those excluded in $config):" >&2
    PS3="Number of the notebook to render: "
    all="all of the above"
    select notebook in "${skipped[@]}" "$all"; do
        [[ -n $notebook ]] && break
        echo "Enter a number from 1 to $((${#skipped[@]} + 1)), or press Ctrl-C to quit." >&2
    done || die "no notebook selected"
    if [[ $notebook == "$all" ]]; then
        notebooks=("${skipped[@]}")
    else
        notebooks=("$notebook")
    fi
fi

# Creating the link fails if the backup exists, so two runs cannot overlap.
ln "$config" "$backup" 2>/dev/null ||
    die "cannot create $backup. If it exists, another render is running, or one was killed; in the latter case run: mv $backup $config"
trap 'rm -f "$swapped"; mv -f "$backup" "$config"' EXIT
trap 'exit 130' INT TERM

# Replace the list under "  render:" with the selected notebooks.
entries=$(printf '    - "%s"\n' "${notebooks[@]}")
ENTRIES=$entries awk '
    skipping && /^    - / { next }
    { skipping = 0 }
    /^  render:[[:space:]]*$/ { print; print ENVIRON["ENTRIES"]; skipping = 1; found = 1; next }
    { print }
    END { exit !found }
' "$config" > "$swapped" || die "could not find the render list in $config"
mv -f "$swapped" "$config"

if [[ -n "${INSPECT:-}" ]]; then
    quarto inspect | grep -A $((${#notebooks[@]} + 1)) '"input"'
else
    quarto render -M freeze:false "$@"
fi
