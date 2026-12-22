#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="$repo_root/website/dist"

mkdir -p "$output/docs/screenshots"
rm -f "$output/docs/screenshots/main-window.png" "$output/docs/screenshots/characters.png"
cp "$repo_root/website/index.html" "$repo_root/website/site.css" "$repo_root/website/site.js" "$output/"
cp "$repo_root/logo.png" "$output/logo.png"
cp "$repo_root/icons/io.github.crhy.voxa.ico" "$output/favicon.ico"
cp "$repo_root/icons/io.github.crhy.voxa-32.png" "$output/favicon-32.png"
cp "$repo_root/icons/io.github.crhy.voxa-256.png" "$output/apple-touch-icon.png"
cp "$repo_root/docs/screenshots/voxa-hiroshi.png" "$output/docs/screenshots/voxa-hiroshi.png"
cp "$repo_root/docs/screenshots/voxa-grace.png" "$output/docs/screenshots/voxa-grace.png"
cp "$repo_root/docs/screenshots/voxa-aoife.jpg" "$output/docs/screenshots/voxa-aoife.jpg"
cp "$repo_root/docs/screenshots/voxa-and-voxatest-passed.png" "$output/docs/screenshots/voxa-and-voxatest-passed.png"
