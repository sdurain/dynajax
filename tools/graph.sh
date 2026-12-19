#!/usr/bin/env bash
# Knowledge graph of the code (graphify, local analysis without any LLM) at a commit:
#
#   tools/graph.sh [ref]     default ref: HEAD
#
# Builds from `git archive <ref> dyna_jax` in a temporary folder (the checkout stays untouched), then
# writes docs/graph/GRAPH_REPORT.md (hubs, communities: the map a new session reads) and
# docs/graph/graph.html (the clickable map). Both are ignored by git: run it when you need the map.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
ref="${1:-HEAD}"
graphify="${GRAPHIFY:-$HOME/venv-graphify/bin/graphify}"
[ -x "$graphify" ] || { echo "graphify missing: python -m venv ~/venv-graphify && ~/venv-graphify/bin/pip install graphifyy" >&2; exit 2; }
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$ref" dyna_jax | tar -x -C "$tmp"
(cd "$tmp" && "$graphify" update dyna_jax > /dev/null)
mkdir -p docs/graph
sha=$(git rev-parse --short "$ref")
{ echo "<!-- graphify update dyna_jax at $sha; regenerate with tools/graph.sh -->"; cat "$tmp/dyna_jax/graphify-out/GRAPH_REPORT.md"; } > docs/graph/GRAPH_REPORT.md
cp "$tmp/dyna_jax/graphify-out/graph.html" docs/graph/graph.html
echo "docs/graph/GRAPH_REPORT.md and docs/graph/graph.html written for $sha"
