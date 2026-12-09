#!/usr/bin/env bash
# Install Kiwibro into the Ubuntu/GNOME application grid (no root needed).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPS_DIR="$HOME/.local/share/applications"

# The optional native kernels (Sense heads and embeddings) are a small Rust crate. Build it
# so this release takes the fast path; the Python twin remains the reference when cargo or
# the crate is absent, and KIWIBRO_NATIVE=0 disables the library at runtime.
if [[ -f "$ROOT/native/Cargo.toml" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    if cargo build --release --offline --quiet --manifest-path "$ROOT/native/Cargo.toml"; then
      echo "Native core built in $ROOT/native/target/release"
    else
      echo "Kiwibro: the native core did not build; the Python core will be used." >&2
    fi
  fi
fi
ICON_ROOT="$HOME/.local/share/icons/hicolor"

mkdir -p "$APPS_DIR"

sed "s|@ROOT@|$ROOT|g" "$ROOT/scripts/kiwibro.desktop.in" > "$APPS_DIR/kiwibro.desktop"
chmod +x "$APPS_DIR/kiwibro.desktop"

install -Dm644 "$ROOT/static/img/kiwibro.svg" "$ICON_ROOT/scalable/apps/kiwibro.svg" 2>/dev/null || true
for size in 64 128 256 512; do
  src="$ROOT/static/img/kiwibro-${size}.png"
  if [[ -f "$src" ]]; then
    install -Dm644 "$src" "$ICON_ROOT/${size}x${size}/apps/kiwibro.png"
  fi
done

# `kiwibro`, `kiwibro --restart`, `kiwibro --quit` from a terminal.
mkdir -p "$HOME/.local/bin"
ln -sfn "$ROOT/scripts/kiwibro.sh" "$HOME/.local/bin/kiwibro"

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS_DIR" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$ICON_ROOT" >/dev/null 2>&1 || true

echo "Kiwibro installed. Open it from your app grid (search “Kiwibro”) or run \`kiwibro\`."
echo "Right-click its icon for Restart / Quit. It shows as \"kiwibro\" in system monitors."
