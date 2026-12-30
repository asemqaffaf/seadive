#!/bin/sh
# Installs the newest Seadive in the Applications folder:
#   curl -fsSL https://asemqaffaf.github.io/seadive/install.sh | sh
# It downloads the released zip from GitHub, compares its checksum, and copies the app. It needs no password and
# changes no setting of macOS. Seadive is not checked by Apple: run this only if you trust its source,
# https://github.com/asemqaffaf/seadive. To install somewhere else: ... | SEADIVE_DIR="$HOME/Applications" sh
set -eu

RELEASES="https://github.com/asemqaffaf/seadive/releases"

fail() { echo "Seadive was not installed: $1" >&2; exit 1; }

# All in a function, so that a download cut short runs nothing.
main() {
    [ "$(uname -s)" = Darwin ] || fail "it needs a Mac."
    [ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" = 1 ] || fail "it needs a Mac with Apple silicon."
    sw_vers -productVersion | awk -F. '{ exit !($1 > 14 || ($1 == 14 && $2 >= 5)) }' || fail "it needs macOS 14.5 or later."

    folder="${SEADIVE_DIR:-/Applications}"
    [ -n "${SEADIVE_DIR:-}" ] || [ -w "$folder" ] || folder="$HOME/Applications"
    app="$folder/Seadive.app"
    if [ -e "$app" ]; then
        id="$(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist" 2>/dev/null || true)"
        [ "$id" = io.github.asemqaffaf.seadive ] || fail "$app is a different app. Move it away first."
        ! pgrep -f "^$app/Contents/MacOS/" > /dev/null || fail "Seadive is open. Quit it and try again."
    fi

    work="$(mktemp -d)"
    trap 'rm -rf "$work"' EXIT
    trap 'exit 1' HUP INT TERM

    latest="$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$RELEASES/latest")" || fail "GitHub did not answer."
    version="${latest##*/v}"
    case "$version" in ""|*[!0-9.]*) fail "the newest version was not found." ;; esac
    zip="Seadive-$version.zip"
    echo "Downloading Seadive $version"
    curl -fL --progress-bar -o "$work/$zip" "$RELEASES/download/v$version/$zip" || fail "the download stopped."
    curl -fsSL -o "$work/SHA256.txt" "$RELEASES/download/v$version/SHA256.txt" || fail "the checksum was not found."
    (cd "$work" && grep -F "  $zip" SHA256.txt | shasum -a 256 -c - > /dev/null 2>&1) || fail "the checksum does not match."

    ditto -x -k "$work/$zip" "$work/new"
    codesign --verify --deep "$work/new/Seadive.app" 2>/dev/null || fail "the app in the zip is damaged."
    mkdir -p "$folder"
    # The version that is there comes back if the new one cannot be copied.
    [ ! -e "$app" ] || mv "$app" "$work/old.app" || fail "the old version could not be replaced."
    if ! ditto "$work/new/Seadive.app" "$app"; then
        rm -rf "$app"
        [ ! -e "$work/old.app" ] || mv "$work/old.app" "$app"
        fail "the app could not be copied to $folder."
    fi
    echo "Seadive $version is in $folder. Open it with: open \"$app\""
}

main
