#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf '%s\n' 'Usage: bash nutshellgpu_backend/run_openroad.sh PATH_TO_NUTSHELLGPUBACKEND' >&2
    exit 2
fi

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
upstream=$(cd -- "$1" && pwd)
set -a
source "$here/student.conf"
BASELINE_DIR=${BASELINE_DIR:-/work/baseline_showcase}
RESUME=${RESUME:-0}
set +a
cd -- "$upstream"
exec bash flow/docker_run.sh
