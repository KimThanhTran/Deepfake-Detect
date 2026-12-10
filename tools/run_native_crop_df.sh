#!/usr/bin/env bash
# DiffusionForensics at native size, center-cropped to a multiple of 4 (its images have odd sides, so the strict
# native mode skips every subset). Not the official protocol. Resumable per subset: a finished subset keeps its own
# scores.csv, and the merged results/native_scores/<model>_DiffusionForensics-crop4/scores.csv is built at the end.
# Run in the train container:  bash tools/run_native_crop_df.sh NPR   (or npr_adaptive_aug / adaptive_only)
set -u
MODEL=${1:?usage: run_native_crop_df.sh <weights name without .pth>}
ROOT=dataset/DiffusionForensics/DiffusionForensics
OUT="results/native_scores/${MODEL}_DiffusionForensics-crop4"
mkdir -p "$OUT/parts"
for sub in $(ls "$ROOT"); do
  [ -f "$OUT/parts/$sub/scores.csv" ] && { echo "skip $sub"; continue; }
  echo "$(date '+%F %T') start $sub"
  python tools/eval_report.py --model_path "weights/$MODEL.pth" --dataroot "$ROOT" --subsets "$sub" \
    --native --native_crop_multiple 4 --save_scores --out_dir "$OUT/parts/$sub" \
    --label "$MODEL - DiffusionForensics/$sub (native, crop4)" --num_workers 2 \
    > "$OUT/parts/eval_$sub.log" 2>&1 \
    && echo "$(date '+%F %T') done $sub $(grep -m1 "^$sub" "$OUT/parts/eval_$sub.log" | cut -c1-110)" \
    || echo "$(date '+%F %T') FAILED $sub"
done
n=$(ls "$ROOT" | wc -l)
if [ "$(ls "$OUT"/parts/*/scores.csv 2>/dev/null | wc -l)" -eq "$n" ]; then
  head -1 "$OUT/parts/$(ls "$ROOT" | head -1)/scores.csv" > "$OUT/scores.csv"
  for sub in $(ls "$ROOT"); do tail -n +2 "$OUT/parts/$sub/scores.csv" >> "$OUT/scores.csv"; done
  echo "$(date '+%F %T') done all $OUT"
else
  echo "$(date '+%F %T') INCOMPLETE $OUT"
fi
