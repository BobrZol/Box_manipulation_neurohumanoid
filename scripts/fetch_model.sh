#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ref=jrbrdh8383/yoloe26s-boxes-640/3
dir="artifacts/$ref"
name=best_single_model.pt
sha=15cc3a3f92c2de7c357ae43bd16e651c8c024bcab7a7fec3c7c9a77c178addac
mkdir -p "$dir"
if [[ -f "$dir/$name" ]] && echo "$sha  $dir/$name" | sha256sum -c -; then
    exit 0
fi
tmp=$(mktemp -d "$dir/.fetch.XXXXXX")
trap 'rm -r -- "$tmp"' EXIT
if [[ -n ${1:-} ]]; then
    cp -- "$1" "$tmp/$name"
else
    if git lfs version >/dev/null 2>&1 && git lfs pull --include="$dir/$name" --exclude="" origin; then
        if echo "$sha  $dir/$name" | sha256sum -c -; then exit 0; fi
    fi
    kaggle kernels output "$ref" -p "$tmp" --page-size 100 --file-pattern '^best_single_model\.pt$'
fi
echo "$sha  $tmp/$name" | sha256sum -c -
mv "$tmp/$name" "$dir/$name"
