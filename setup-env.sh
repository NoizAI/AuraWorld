#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1

wheel=.deps/wheels/flash_attn_3-3.0.0-cp310-abi3-linux_x86_64.whl
usage="Usage: ./setup-env.sh [--flash3]
Default attention is SDPA. Optional --flash3 requires a local wheel at $wheel."
[[ $# -le 1 ]] || { echo "$usage" >&2; exit 2; }
case "${1:-}" in
  -h|--help) echo "$usage"; exit 0 ;;
  --flash3)
    echo "063a04fcde90d583dcb076e39fa8be9b40fd3fbdef8afc2973ea548fd88a66e6  $wheel" | sha256sum -c -
    ;;
  "") ;;
  *) echo "$usage" >&2; exit 2 ;;
esac

py=.venv/bin/python
if [[ ! -x $py ]]; then
  if [[ ! -x .python/bin/python ]]; then
    CONDA_PKGS_DIRS="$PWD/.cache/conda" conda env create -y -p "$PWD/.python" -f environment.yml
  fi
  .python/bin/python -m venv .venv
fi
"$py" -c 'import sys; sys.exit(0 if sys.version_info[:3] == (3, 10, 21) else "Expected Python 3.10.21 in .venv")'

backend=.deps/musubi-h3
revision=c4dc6b8038c114f730f1aa24a98064de3bd62437
patch=aura/assets/musubi-h3.patch
echo "28d1295c80c5de31e2689d4351e8e601e4f5e5d37592a011416b2cf4a0104cd0  $patch" | sha256sum -c -
[[ -e $backend/.git ]] || git init -q "$backend"
if ! git -C "$backend" rev-parse --verify --quiet HEAD >/dev/null; then
  git -C "$backend" fetch --depth 1 https://github.com/kohya-ss/musubi-tuner.git "$revision"
  git -C "$backend" checkout -q --detach "$revision"
fi
[[ $(git -C "$backend" rev-parse HEAD) == "$revision" ]] || { echo "Unexpected H3 revision" >&2; exit 1; }
if git -C "$backend" diff --quiet HEAD; then
  git -C "$backend" apply "$PWD/$patch"
fi
# Compare the pinned patch independently of the user's diff presentation settings.
GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 git -C "$backend" diff \
  --no-color --no-ext-diff --no-textconv --abbrev=7 --src-prefix=a/ --dst-prefix=b/ HEAD | cmp - "$patch" || {
  echo "Unexpected changes in $backend. Check local edits before retrying." >&2; exit 1;
}

"$py" -m pip install -r requirements.txt -e "$backend" -e .
if [[ ${1:-} == --flash3 ]]; then
  "$py" -m pip install --no-deps "$wheel"
fi
"$py" -m pip check
echo "Run 'source .venv/bin/activate' in the repository root."
