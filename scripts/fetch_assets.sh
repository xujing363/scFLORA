#!/usr/bin/env bash
# Download the released inference assets (family space + 47 species gene tables)
# from the GitHub release of the same checkpoint version, then verify every checksum.
#
#   bash scripts/fetch_assets.sh [DEST]        # DEST defaults to ./assets
#
# Requires: curl, sha256sum. The download is resumable: existing files are skipped,
# and a partial file can be re-fetched by deleting it.
set -euo pipefail

VER="${SCFLORA_RELEASE:-v1.0}"
BASE="https://github.com/xujing363/scFLORA/releases/download/${VER}"
DEST="${1:-assets}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SUMS="${ROOT}/docs/SHA256SUMS.txt"

[ -f "${SUMS}" ] || { echo "missing ${SUMS}" >&2; exit 1; }
mkdir -p "${DEST}/genes"

fetch() {  # fetch REMOTE_NAME LOCAL_PATH
  local name="$1" out="$2"
  if [ -s "${out}" ]; then echo "have  ${out}"; return 0; fi
  echo "fetch ${name}"
  curl -fL --retry 5 --retry-delay 5 --continue-at - -o "${out}.part" "${BASE}/${name}"
  mv "${out}.part" "${out}"
}

fetch family_space.npz "${DEST}/family_space.npz"
fetch scflora_v1.pt   "${DEST}/scflora_v1.pt"
# Release assets are flat (asset names cannot contain "/"); gene tables live in DEST/genes/.
grep -E '^[0-9a-f]{64}  genes/' "${SUMS}" | awk '{print $2}' | while read -r rel; do
  fetch "$(basename "${rel}")" "${DEST}/${rel}"
done

echo "verifying checksums ..."
(cd "${DEST}" && sha256sum -c "${SUMS}")
echo "assets ready in ${DEST}"
