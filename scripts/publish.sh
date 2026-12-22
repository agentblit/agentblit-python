#!/usr/bin/env bash
# Test, build and publish the committed version of this package to PyPI.
#
#   scripts/publish.sh             test, build, upload (asks for a PyPI token)
#   scripts/publish.sh --dry-run   everything except the upload
#   --skip-tests                   do not run the test suite
#
# Set PYTHON to choose an interpreter. Set TWINE_PASSWORD to skip the prompt.
set -euo pipefail
cd "$(dirname "$0")/.."

dry_run=0 skip_tests=0
for arg in "$@"; do
  case "$arg" in
    --dry-run) dry_run=1 ;;
    --skip-tests) skip_tests=1 ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

if ! git -c core.fileMode=false diff --quiet HEAD --; then
  echo "Uncommitted changes. Commit them first; only committed code is published." >&2
  exit 1
fi

python="${PYTHON:-}"
if [[ -z "$python" ]]; then
  for candidate in python3.13 python3.14 python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null; then python="$candidate"; break; fi
  done
fi
if (( ! skip_tests )) && ! "$python" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
  echo "Tests need Python 3.10 or newer. Install it with: brew install python@3.13" >&2
  exit 1
fi

version="$(git show HEAD:pyproject.toml | sed -n 's/^version = "\(.*\)"/\1/p')"
init_version="$(git show HEAD:agentblit/__init__.py | sed -n 's/^__version__ = "\(.*\)"/\1/p')"
if [[ -z "$version" || "$version" != "$init_version" ]]; then
  echo "Version mismatch: pyproject.toml '$version', __init__.py '$init_version'." >&2
  exit 1
fi
status="$(curl -s -m 20 -o /dev/null -w '%{http_code}' "https://pypi.org/pypi/agentblit/$version/json" || true)"
case "$status" in
  404) ;;
  200) echo "agentblit $version is already on PyPI. Bump the version first." >&2; exit 1 ;;
  *) echo "Could not check PyPI (HTTP $status)." >&2; exit 1 ;;
esac

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir "$tmp/src"
git archive HEAD | tar -x -C "$tmp/src"
echo "Preparing agentblit $version from $(git rev-parse --short HEAD) with $("$python" --version)"
"$python" -m venv "$tmp/venv"
"$tmp/venv/bin/python" -m pip install -q --upgrade pip
"$tmp/venv/bin/python" -m pip install -q build twine

if (( ! skip_tests )); then
  "$tmp/venv/bin/python" -m pip install -q "$tmp/src" pytest pytest-asyncio
  (cd "$tmp/src" && "$tmp/venv/bin/python" -m pytest -q)
fi

"$tmp/venv/bin/python" -m build --outdir "$tmp/dist" "$tmp/src" >"$tmp/build.log" 2>&1 \
  || { cat "$tmp/build.log" >&2; exit 1; }
"$tmp/venv/bin/twine" check --strict "$tmp"/dist/*

if (( dry_run )); then
  echo "Dry run: agentblit $version is ready, nothing uploaded."
  exit 0
fi
TWINE_USERNAME=__token__ "$tmp/venv/bin/twine" upload "$tmp"/dist/*
echo "Published: https://pypi.org/project/agentblit/$version/"
