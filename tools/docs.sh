#!/usr/bin/env bash
# The DynaJAX documentation site (docs/site; decision docs/decisions/2026-12-15-documentation-site.md).
#
#   tools/docs.sh               build the site, the examples executed (incremental: an unchanged script is not run
#                               again), every warning an error; the pages in docs/site/_build/html/index.html
#   tools/docs.sh --fast        the prose and the API alone, the examples not executed (a quick look)
#   tools/docs.sh --clean       remove the build and every generated page first
#   tools/docs.sh --linkcheck   also check the external links (needs the network)
#   tools/docs.sh --version V   build version V into docs/site/_build/html/V (published by the workflow
#                               .github/workflows/docs.yml with the switcher of docs/site/versions.json)
#   tools/docs.sh --serve       rebuild on each change and serve on http://127.0.0.1:8000 (sphinx-autobuild)
#   tools/docs.sh --jobs N      run N examples at a time (default 1: the machine is shared)
#
# Python: $DYNA_JAX_DOCS_PYTHON, else ~/venv-dyna-jax-docs/bin/python, else the python of the PATH; it needs the
# extra "docs" (pip install -e ".[docs]"). The examples run on the CPU (JAX_PLATFORMS=cpu), in float64.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SITE="$ROOT/docs/site"
PY="${DYNA_JAX_DOCS_PYTHON:-}"
if [[ -z "$PY" ]]; then
    if [[ -x "$HOME/venv-dyna-jax-docs/bin/python" ]]; then PY="$HOME/venv-dyna-jax-docs/bin/python"; else PY=python; fi
fi

fast=0; clean=0; linkcheck=0; serve=0; jobs=1; version="dev"; out=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --fast) fast=1 ;;
        --clean) clean=1 ;;
        --linkcheck) linkcheck=1 ;;
        --serve) serve=1 ;;
        --jobs|--version)
            if [[ $# -lt 2 ]]; then echo "tools/docs.sh: $1 takes a value (--help)" >&2; exit 2; fi
            if [[ $1 == --jobs ]]; then jobs="$2"; else version="$2"; out="$SITE/_build/html/$2"; fi
            shift ;;
        -h|--help) sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "tools/docs.sh: unknown option $1 (--help)" >&2; exit 2 ;;
    esac
    shift
done
out="${out:-$SITE/_build/html}"

if ! "$PY" -c "import sphinx, sphinx_gallery, pydata_sphinx_theme, myst_parser, sphinx_design" 2>/dev/null; then
    echo "tools/docs.sh: $PY lacks the documentation packages: python -m pip install -e \".[docs]\"" >&2
    exit 2
fi

if [[ $clean == 1 ]]; then
    rm -rf "$SITE/_build" "$SITE/api/generated" "$SITE/api/modules" "$SITE/api/backreferences" \
           "$SITE/getting_started/first_steps" "$SITE/learn" "$SITE/verification/checks" "$SITE/sg_execution_times.rst" \
           "$SITE/sg_api_usage.rst" "$SITE/gallery"     # gallery: the pages of a build before 19/12/2026
    find "$SITE/api" -maxdepth 1 -name "*.rst" ! -name index.rst -delete
fi

export JAX_PLATFORMS=cpu MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true PYTHONHASHSEED=0
export DYNA_JAX_DOCS_VERSION="$version" DYNA_JAX_DOCS_JOBS="$jobs"
if [[ $fast == 1 ]]; then export DYNA_JAX_DOCS_EXECUTE=0; fi
cd "$ROOT"

if [[ $serve == 1 ]]; then
    # The folders the build writes are ignored (anchored on the site: the sources of docs/site/sources/learn and
    # docs/site/sources/checks are watched), else each build would trigger the next.
    exec "$PY" -m sphinx_autobuild "$SITE" "$out" --watch "$ROOT/dyna_jax" --port 8000 --host 127.0.0.1 \
        --ignore "$SITE/_build/*" --ignore "$SITE/learn/*" --ignore "$SITE/verification/checks/*" \
        --ignore "$SITE/getting_started/first_steps/*" --ignore "$SITE/api/generated/*" \
        --ignore "$SITE/api/modules/*" --ignore "$SITE/api/backreferences/*" \
        --ignore "$SITE/sg_*.rst"
fi

began=$(date +%s)
"$PY" -m sphinx -b html "$SITE" "$out" -W --keep-going -n -q -j 1
echo "tools/docs.sh: site built in $(( $(date +%s) - began )) s: $out/index.html"

if [[ $linkcheck == 1 ]]; then
    "$PY" -m sphinx -b linkcheck "$SITE" "$SITE/_build/linkcheck" -q -j 4
    echo "tools/docs.sh: external links checked: $SITE/_build/linkcheck/output.txt"
fi
