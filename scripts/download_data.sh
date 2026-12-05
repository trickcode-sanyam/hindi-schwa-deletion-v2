#!/usr/bin/env sh
# Download the public Hindi pronunciation dictionary used by this project.
# Source: Arora, Gessler & Schneider (ACL 2020), hindi/data/extra_large.csv,
# derived from the McGregor Oxford Hindi-English Dictionary. It is not
# redistributed in this repository because its reuse terms are unclear.
set -eu
cd "$(dirname "$0")/.."

COMMIT=9959ab8a8bc15e262c3e6cad961265b5a3eeae7f
URL="https://raw.githubusercontent.com/aryamanarora/schwa-deletion/${COMMIT}/hindi/data/extra_large.csv"
EXPECTED=97adc3654c9476311bd806de36f76ebd32bc07d85aab05a438ca47314952c048
OUT=data/source_extra_large.csv

mkdir -p data
curl -fL --retry 3 -o "$OUT" "$URL"
ACTUAL=$(shasum -a 256 "$OUT" 2>/dev/null || sha256sum "$OUT")
ACTUAL=${ACTUAL%% *}
if [ "$ACTUAL" != "$EXPECTED" ]; then
  echo "Checksum mismatch for $OUT (got $ACTUAL)" >&2
  exit 1
fi
echo "Saved $OUT (checksum verified)"
