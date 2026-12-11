#!/usr/bin/env bash
# Resumable native-size (no resize, no crop) evaluation of one checkpoint on GANGen and three other benchmarks (DiffusionForensics has odd sides everywhere: see run_native_crop_df.sh).
# Subsets with a side not divisible by the model's required multiple are skipped and listed in the log.
# Run inside the train container:  bash tools/run_native_suite.sh NPR   (or npr_adaptive_aug / adaptive_only)
set -u
MODEL=${1:?usage: run_native_suite.sh <weights name without .pth>}

declare -A ROOTS=(
  [Diffusion1kStep]=dataset/Diffusion1kStep/Diffusion1kStep
  [UniversalFakeDetect]=dataset/UniversalFakeDetect/UniversalFakeDetect
  [GANGen-Detection]=dataset/GANGen-Detection/GANGen-Detection
  [ForenSynths-test]=dataset/ForenSynths/ForenSynths/test
)
mkdir -p results/native_scores
for ds in GANGen-Detection Diffusion1kStep UniversalFakeDetect ForenSynths-test; do
  out="results/native_scores/${MODEL}_$ds"
  if [ -f "$out/scores.csv" ]; then echo "skip $out"; continue; fi
  echo "$(date '+%F %T') start $out"
  python tools/eval_report.py --model_path "weights/$MODEL.pth" --dataroot "${ROOTS[$ds]}" --native --skip_invalid \
    --save_scores --out_dir "$out" --label "$MODEL - $ds (native)" --num_workers 2 \
    > "results/native_scores/eval_${MODEL}_$ds.log" 2>&1 \
    && echo "$(date '+%F %T') done $out $(grep MEAN "results/native_scores/eval_${MODEL}_$ds.log")" \
    || echo "$(date '+%F %T') FAILED $out"
done
