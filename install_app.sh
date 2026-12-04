#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

mkdir -p "$APP_DIR"
cp "$SCRIPT_DIR/anime-aura.desktop" "$APP_DIR/anime-aura.desktop"
chmod +x "$APP_DIR/anime-aura.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "$APP_DIR" || true
fi

echo "Installed Anime Gesture Aura to $APP_DIR/anime-aura.desktop"
echo "You can now launch 'Anime Gesture Aura' from your Applications menu!"
