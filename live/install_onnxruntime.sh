#!/bin/sh
# Install the ONNX Runtime GPU build used by lazarus-live into the user's home. No root access is needed.
# Usage: live/install_onnxruntime.sh [CUDA_LIB_DIR ...]
# CUDA 13 and cuDNN 9 libraries are linked from the given folders, or taken from a Python environment that has
# the nvidia-* packages (set LAZARUS_PYTHON to that interpreter).
set -eu
VERSION=1.31.1
DEST="${LAZARUS_ORT_DIR:-$HOME/.local/lib/lazarus-live/onnxruntime}"
NAME="onnxruntime-linux-x64-gpu_cuda13-$VERSION"

if [ ! -f "$DEST/lib/libonnxruntime.so.$VERSION" ]; then
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    echo "Downloading $NAME..."
    curl -fL --retry 3 -o "$TMP/ort.tgz" "https://github.com/microsoft/onnxruntime/releases/download/v$VERSION/$NAME.tgz"
    tar -xzf "$TMP/ort.tgz" -C "$TMP"
    rm -rf "$DEST"
    mkdir -p "$(dirname "$DEST")"
    mv "$TMP/$NAME" "$DEST"
fi

LIBS="$DEST/lib/cuda"
mkdir -p "$LIBS"
if [ "$#" -eq 0 ]; then
    PY="${LAZARUS_PYTHON:-python3}"
    NV="$("$PY" -c 'import importlib.util,os; s=importlib.util.find_spec("nvidia"); print(list(s.submodule_search_locations)[0] if s else "")' 2>/dev/null || true)"
    if [ -n "$NV" ]; then
        set -- "$NV/cu13/lib" "$NV/cudnn/lib"
    fi
fi
for d in "$@"; do
    for f in "$d"/*.so*; do
        [ -e "$f" ] && ln -sf "$(realpath "$f")" "$LIBS/$(basename "$f")"
    done
done
if [ ! -e "$LIBS/libcudart.so.13" ] || [ ! -e "$LIBS/libcudnn.so.9" ]; then
    echo "CUDA 13 / cuDNN 9 libraries were not found. Pass their folders as arguments or set LAZARUS_CUDA_LIBS." >&2
fi
echo "ONNX Runtime $VERSION installed in $DEST"
