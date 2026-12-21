#!/bin/zsh
# Added by dai10512 (2026) for the Apple Silicon port. Licensed under the Tencent Hunyuan 3D 2.0 Community License (see LICENSE).
# Builds Hunyuan3D.app (a small native window around the local web UI).
# usage: mac_app/build.sh [output dir]   (default: ~/Applications)
# Run it again after moving the repository: the app remembers the repository path.
set -euo pipefail
here="${0:A:h}"
repo="${here:h}"
out="${1:-$HOME/Applications}"
app="$out/Hunyuan3D.app"
mkdir -p "$out"
tmp="$(mktemp -d "$out/.hunyuan3d-build.XXXXXX")"
mkdir -p "$tmp/Hunyuan3D.app/Contents/MacOS" "$tmp/Hunyuan3D.app/Contents/Resources"
swiftc -O "$here/main.swift" -o "$tmp/Hunyuan3D.app/Contents/MacOS/Hunyuan3D"
cat > "$tmp/Hunyuan3D.app/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Hunyuan3D</string>
<key>CFBundleDisplayName</key><string>Hunyuan3D</string>
<key>CFBundleIdentifier</key><string>local.hunyuan3d.app</string>
<key>CFBundleExecutable</key><string>Hunyuan3D</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundleVersion</key><string>1</string>
<key>LSMinimumSystemVersion</key><string>13.0</string>
<key>NSHighResolutionCapable</key><true/>
<key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
<key>HYRepoPath</key><string>$repo</string>
</dict></plist>
EOF
codesign --force --sign - "$tmp/Hunyuan3D.app" >/dev/null 2>&1 || true
mkdir -p "$out"
rm -rf "$app"
mv "$tmp/Hunyuan3D.app" "$app"
rmdir "$tmp"
echo "built $app (repo: $repo)"
