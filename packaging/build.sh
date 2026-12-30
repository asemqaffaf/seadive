#!/bin/sh
# Set SIGN_ID ("Developer ID Application: Name (TEAM)") and NOTARY_PROFILE (made with `xcrun notarytool store-credentials`)
# to have the app signed and checked by Apple.
# Build dist/Seadive.app and dist/Seadive-<version>.zip. Needs uv (https://docs.astral.sh/uv/) and a Mac.
set -eu
cd "$(dirname "$0")/.."
# A Python of its own: one from Homebrew runs only on the macOS version it was built for.
export UV_PROJECT_ENVIRONMENT="$PWD/build/venv"
uv sync --quiet --frozen --managed-python --python 3.11 --extra desktop --extra gemini --extra claude --extra build
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PY" packaging/prepare.py build
"$PY" -m PyInstaller --noconfirm --log-level WARN --distpath dist --workpath build/pyinstaller packaging/Seadive.spec
./dist/Seadive.app/Contents/MacOS/Seadive --self-test
VERSION="$("$PY" -c 'import hai; print(hai.__version__)')"
ditto -c -k --keepParent dist/Seadive.app "dist/Seadive-$VERSION.zip"
if [ -n "${SIGN_ID:-}" ] && [ -n "${NOTARY_PROFILE:-}" ]; then
    xcrun notarytool submit "dist/Seadive-$VERSION.zip" --keychain-profile "$NOTARY_PROFILE" --wait
    xcrun stapler staple dist/Seadive.app  # Fails if Apple refused the app.
    ditto -c -k --keepParent dist/Seadive.app "dist/Seadive-$VERSION.zip"
    spctl --assess --type execute dist/Seadive.app
fi
echo "dist/Seadive-$VERSION.zip"
