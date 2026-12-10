#!/usr/bin/env bash
# Installs the CPU runtime Kiwibro needs to run Basil-1B: a private Python 3.12 environment with
# CPU PyTorch, plus the three plain-PyTorch files of Rhine AI Lab's inference package, pinned to
# one commit and checked against known hashes. Nothing outside the runtime folder is touched.
# usage: install_basil.sh [data_dir]   (default ~/.local/share/kiwibro)
set -euo pipefail

DATA_DIR="${1:-${XDG_DATA_HOME:-$HOME/.local/share}/kiwibro}"
HOME_DIR="$DATA_DIR/runtime/basil"
COMMIT="e3a743a21e294576e3daacb8799cbf51a4f2185c"
RAW="https://raw.githubusercontent.com/Rhine-AI-Lab/basil/$COMMIT/src/basil_infer"
declare -A HASH=(
  [model.py]=73f7adaf9df208dece0171b1f5250a338042728716ab523296e675ec01b4acda
  [dit.py]=5a76dcbf95fda6d1c15f0b9194f3dcdd5263222360f4d4e527ea616bcb6779ba
  [formatting.py]=27793571cdad2d9cb2351813961a89352730210466764698496e2eda77f55b58
)

command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)." >&2; exit 1; }
mkdir -p "$HOME_DIR/src"
if [ ! -x "$HOME_DIR/venv/bin/python" ]; then
  uv venv --python 3.12 "$HOME_DIR/venv"
fi
uv pip install --python "$HOME_DIR/venv/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$HOME_DIR/venv/bin/python" numpy tokenizers safetensors

for file in "${!HASH[@]}"; do
  part="$(mktemp "$HOME_DIR/src/.$file.XXXXXX")"
  curl -fsSL --retry 3 -o "$part" "$RAW/$file"
  if [ "$(sha256sum "$part" | cut -d' ' -f1)" != "${HASH[$file]}" ]; then
    rm -f "$part"
    echo "$file does not match the pinned version; nothing was installed." >&2
    exit 1
  fi
  mv "$part" "$HOME_DIR/src/$file"
done
echo "$COMMIT" > "$HOME_DIR/src/COMMIT"
echo "Basil CPU runtime ready in $HOME_DIR"
