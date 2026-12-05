#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: bash cuda_mnist/run.sh v7|v8 mmap|fread|pread smoke|benchmark IMAGES_IDX LABELS_IDX'
}

if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# != 5 ]]; then usage >&2; exit 2; fi

version=$1
reader=$2
mode=$3
images=$4
labels=$5
case "$version:$reader" in
    v7:mmap|v7:fread|v8:mmap|v8:pread) ;;
    *) usage >&2; exit 2 ;;
esac
case "$mode" in
    smoke|benchmark) ;;
    *) usage >&2; exit 2 ;;
esac

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sm=${SM:-90}
avx=${AVX512:-0}
build="build/sm-${sm}-avx${avx}"
make -C "$here" "SM=$sm" "AVX512=$avx" "BUILD_DIR=$build" "$version"
binary="$here/$build/$version-bench"
weights="$here/model/cnn-4x8.bin"

if [[ $version == v8 ]]; then
    exec "$binary" "$reader" "$mode" "$images" "$labels" "$weights" "$here/model/v8-reference.i32"
fi

if [[ $reader == mmap ]]; then reader=zerocopy; fi
if [[ $mode == benchmark ]]; then mode=official; fi
output=$(mktemp -d "${TMPDIR:-/tmp}/cuda-mnist-v7.XXXXXXXX")
printf 'V7 result directory: %s\n' "$output"
exec "$binary" --weights "$weights" --images "$images" --labels "$labels" \
    --golden "$here/model/v7-reference.i32" --expected-correct 9788 --output-dir "$output" \
    --mode "$mode" --read-mode "$reader" --pipeline-chunks 8 --pipeline-streams 2 \
    --input uint8 --batch 10000 --variant multi2
