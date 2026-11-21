#!/usr/bin/env bash
# Download the open datasets used in this project into data/raw/.
set -euo pipefail

RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW/bc5cdr" "$RAW/mesh"

fetch() {  # usage: fetch <url> <destination>
  if [[ -s "$2" ]]; then echo "exists, skipping: $2"; return; fi
  curl -fL --retry 3 -o "$2.part" "$1"
  mv "$2.part" "$2"
  echo "downloaded: $2"
}

fetch https://huggingface.co/datasets/bigbio/bc5cdr/resolve/main/CDR_Data.zip "$RAW/bc5cdr/CDR_Data.zip"
python -m zipfile -e "$RAW/bc5cdr/CDR_Data.zip" "$RAW/bc5cdr"

MESH=https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/xmlmesh
fetch "$MESH/desc2026.xml" "$RAW/mesh/desc2026.xml"
fetch "$MESH/supp2026.xml" "$RAW/mesh/supp2026.xml"

(cd "$RAW" && sha256sum bc5cdr/CDR_Data.zip mesh/*.xml | tee SHA256SUMS)