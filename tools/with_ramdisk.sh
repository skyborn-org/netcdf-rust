#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "tools/with_ramdisk.sh requires macOS (Darwin)." >&2
  exit 1
fi

VOLUME_NAME="${NETCDF_RUST_RAMDISK_NAME:-NetcdfRustRAM}"
MOUNT_ROOT="${NETCDF_RUST_RAMDISK_ROOT:-$(printf '/%s' Volumes)}"
VOLUME_PATH="${MOUNT_ROOT}/${VOLUME_NAME}"
TARGET_SUBDIR="${NETCDF_RUST_RAMDISK_SUBDIR:-netcdf-rust-target}"
TARGET_PATH="${VOLUME_PATH}/${TARGET_SUBDIR}"
# 3 GiB in 512-byte blocks (6,291,456 sectors)
SECTORS="${NETCDF_RUST_RAMDISK_SECTORS:-6291456}"

usage() {
  cat <<EOF
Usage:
  $0 <command...>      # Mounts ${VOLUME_PATH} if needed and runs command with CARGO_TARGET_DIR in RAM
  $0 --clean           # Removes only ${TARGET_PATH} inside ${VOLUME_PATH}
  $0 --eject [--force] # Detaches ${VOLUME_PATH} (refuses if sibling caches exist unless --force)
EOF
}

if [[ "${1:-}" == "--clean" ]]; then
  if [[ -d "${TARGET_PATH}" ]]; then
    rm -rf "${TARGET_PATH}"
    echo "Cleaned ${TARGET_PATH}"
  else
    echo "${TARGET_PATH} does not exist."
  fi
  exit 0
fi

if [[ "${1:-}" == "--eject" ]]; then
  FORCE="${2:-}"
  if [[ ! -d "${VOLUME_PATH}" ]]; then
    echo "${VOLUME_PATH} is not mounted."
    exit 0
  fi
  if [[ "${FORCE}" != "--force" ]]; then
    for entry in "${VOLUME_PATH}"/*; do
      [[ -e "${entry}" ]] || continue
      base="$(basename "${entry}")"
      case "${base}" in
        "${TARGET_SUBDIR}"|tmp|.DS_Store|.fseventsd|.metadata_never_index) ;;
        *)
          echo "Refusing to eject ${VOLUME_PATH}: found sibling entry '${base}'. Use --eject --force to override." >&2
          exit 1
          ;;
      esac
    done
  fi
  hdiutil detach "${VOLUME_PATH}"
  echo "Detached ${VOLUME_PATH}"
  exit 0
fi

if [[ $# -eq 0 ]]; then
  usage
  exit 1
fi

if [[ ! -d "${VOLUME_PATH}" ]]; then
  RAW_DEV="$(hdiutil attach -nomount "ram://${SECTORS}" | xargs)"
  diskutil erasevolume APFS "${VOLUME_NAME}" "${RAW_DEV}" >/dev/null
  touch "${VOLUME_PATH}/.metadata_never_index"
fi

mkdir -p "${TARGET_PATH}" "${VOLUME_PATH}/tmp"
touch "${VOLUME_PATH}/.metadata_never_index"

export CARGO_TARGET_DIR="${TARGET_PATH}"
export TMPDIR="${VOLUME_PATH}/tmp"
export PYTHONDONTWRITEBYTECODE=1

exec "$@"
