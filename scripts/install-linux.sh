#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> Building VoiceCover (release)..."
cargo build --release

echo "==> Installing to ~/.local ..."
install -Dm755 "target/release/voicecover" "$HOME/.local/bin/voicecover"
for so in target/release/libonnxruntime_providers_*.so; do
    [ -e "$so" ] && cp -af "$so" "$HOME/.local/bin/"
done
install -Dm644 "assets/logo.svg" "$HOME/.local/share/icons/hicolor/scalable/apps/voicecover.svg"
install -Dm644 "assets/icon-256.png" "$HOME/.local/share/icons/hicolor/256x256/apps/voicecover.png"
install -Dm644 "packaging/linux/voicecover.desktop" "$HOME/.local/share/applications/voicecover.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$HOME/.local/share/applications" || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f "$HOME/.local/share/icons/hicolor" || true
fi

echo "==> Done! Launch 'voicecover' from your launcher or terminal."
