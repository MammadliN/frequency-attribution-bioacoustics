#!/usr/bin/env bash
# Data import (any Linux host with bash, coreutils and python3; standard library only, no job needed). Creates
#   <data_root>/ref_import/meta/   the FNJV metadata tables and the AnuraSet label table
#   <data_root>/models/birdnet_v24/BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite
# with a sha256 manifest. The audio itself stays where it is (raw-audio keys of configs/paths.yaml).
#
#   bash slurm/setup_data.sh            # write + verify (nothing is done when READY exists)
#   bash slurm/setup_data.sh --verify   # only re-check the checksums
#   bash slurm/setup_data.sh --force    # redo even if READY exists
#
# Inputs (environment, read only):
#   PAMWSL_FNJV_578_METADATA_SRC, PAMWSL_FNJV_458_METADATA_SRC   CSV files of the two FNJV collections; required columns:
#       "Número de catálogo" (catalogue number), "Arquivo do registro" (file name), "Code" (species code or IGNORE)
#   PAMWSL_ANURASET_SRC   AnuraSet folder with strong_labels/<site>/*.txt and anuraset/metadata.csv
#   PAMWSL_BIRDNET_SRC    the BirdNET V2.4 FP32 TFLite file
set -euo pipefail
export LC_ALL=C

CODE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
DATA=${PAMWSL_DATA_ROOT:?set PAMWSL_DATA_ROOT (see configs/environment.example.sh)}
DST="$DATA/ref_import"
MODEL_DIR="$DATA/models/birdnet_v24"
MODEL=BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite
MODEL_SHA=55f3e4055b1a13bfa9a2452731d0d34f6a02d6b775a334362665892794165e4c

mode=${1:-}
if [[ "$mode" == "--verify" ]]; then
  (cd "$DST" && sha256sum -c --quiet MANIFEST.sha256) || { echo "ref_import: MANIFEST FAILED ($DST)" >&2; exit 1; }
  echo "$MODEL_SHA  $MODEL_DIR/$MODEL" | sha256sum -c --quiet || { echo "model: FAILED ($MODEL_DIR)" >&2; exit 1; }
  echo "ref_import and model: ok"
  exit 0
fi
if [[ -f "$DST/READY" && "$mode" != "--force" ]]; then
  echo "ref_import already set up ($DST/READY). Use --verify to check or --force to redo."
  exit 0
fi

F578=${PAMWSL_FNJV_578_METADATA_SRC:?set PAMWSL_FNJV_578_METADATA_SRC (metadata CSV of FNJV collection 578)}
F458=${PAMWSL_FNJV_458_METADATA_SRC:?set PAMWSL_FNJV_458_METADATA_SRC (metadata CSV of FNJV collection 458)}
ANURA=${PAMWSL_ANURASET_SRC:?set PAMWSL_ANURASET_SRC (AnuraSet folder)}
BIRDNET=${PAMWSL_BIRDNET_SRC:?set PAMWSL_BIRDNET_SRC (BirdNET V2.4 FP32 TFLite file)}
for p in "$F578" "$F458" "$ANURA/strong_labels" "$ANURA/anuraset/metadata.csv" "$BIRDNET"; do
  [[ -e "$p" ]] || { echo "MISSING input: $p" >&2; exit 1; }
done

copy_file() {  # src dst : copy via .part, then byte-compare
  mkdir -p "$(dirname "$2")"
  cp "$1" "$2.part"
  mv -f "$2.part" "$2"
  cmp -s "$1" "$2" || { echo "copy mismatch: $1" >&2; exit 1; }
}

rm -f "$DST/READY"
copy_file "$F578" "$DST/meta/fnjv578_metadata_filtered_filled.csv"
copy_file "$F458" "$DST/meta/fnjv458_metadata_filtered_filled.csv"
python3 "$CODE/experiments/anuraset_labels.py" --strong-labels "$ANURA/strong_labels" \
  --metadata "$ANURA/anuraset/metadata.csv" --out "$DST/meta/all_labels_combined_converted.csv"
copy_file "$BIRDNET" "$MODEL_DIR/$MODEL"
echo "$MODEL_SHA  $MODEL_DIR/$MODEL" | sha256sum -c --quiet || { echo "$MODEL: not the expected BirdNET V2.4 file" >&2; exit 1; }

(cd "$DST" && find meta -type f ! -name '*.part' -print0 | sort -z | xargs -0 sha256sum) > "$DST/MANIFEST.sha256.part"
mv -f "$DST/MANIFEST.sha256.part" "$DST/MANIFEST.sha256"
sha256sum "$DST/MANIFEST.sha256" | cut -d' ' -f1 > "$DST/READY"
echo "ref_import READY: $(wc -l < "$DST/MANIFEST.sha256") files in $DST/meta"
