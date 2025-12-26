#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# load conda shell hook so `conda activate` works in non-interactive script
CONDA_BASE="$(conda info --base 2>/dev/null || echo /root/autodl-tmp/miniconda3)"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
  . "$CONDA_BASE/etc/profile.d/conda.sh"
else
  eval "$(conda shell.bash hook 2>/dev/null || true)"
fi

usage(){
cat <<EOF
Usage: $0 [options]
Options:
  -c CUTOFF_LEN                  cutoff length (env: CUTOFF_LEN)
  -i INFERENCE_BATCH_SIZE                 per-device batch size (env: INFERENCE_BATCH_SIZE)
  -s SCORE_BATCH_SIZE             per-device score batch size (env: SCORE_BATCH_SIZE)
  -h                            show this help
Examples:
  export BASE_MODELS="Qwen/Qwen3-4B"
  ./run_eval_on_ckpts.sh -s 8 -c 512
EOF
}
: "${INFERENCE_BATCH_SIZE:=1024}"   # default inference batch size
: "${SCORE_BATCH_SIZE:=8}"          # default score batch size
: "${CUTOFF_LEN:=512}"              # default cutoff length
while getopts ":i:s:c:h" opt; do
  case ${opt} in
    i ) INFERENCE_BATCH_SIZE="$OPTARG" ;;
    s ) SCORE_BATCH_SIZE="$OPTARG" ;;
    c ) CUTOFF_LEN="$OPTARG" ;;
    h ) usage; exit 0 ;;
    \? ) echo "Invalid Option: -$OPTARG" 1>&2; usage; exit 1;;
    : ) echo "Invalid Option: -$OPTARG requires an argument" 1>&2; usage; exit 1;;
  esac
done
shift $((OPTIND -1))

MODELS=("Qwen/Qwen3-4B"  "Qwen/Qwen2.5-0.5B-Instruct" "Qwen/Qwen3-1.7B" "Qwen/Qwen2.5-7B")
for model in "${MODELS[@]}"; do
    # Remove the part before /
    model_name="${model#*/}"
    output_dir="eval_results/baseline/"  # directory to save evaluation results
    mkdir -p "$output_dir"
    conda activate finetune
    echo "Evaluating base model: $model_name"
    save_name="$output_dir/${model_name}_outputs.jsonl"
    # Skip if output already exists
    if [ -f "$save_name" ]; then
        echo "Output file $save_name already exists, skipping inference."
        # Check if evaluation file already exists
        echo "Checking evaluation file for base model in $output_dir/${model_name}/"
        if [ -f "$output_dir/${model_name}/scores.csv" ]; then
            echo "Evaluation file for base model already exists, skipping evaluation."
            continue
        else
            # Evaluate safety scores on the outputs
            conda activate safe-rlhf
            python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir"
            conda activate finetune
        fi
    elif [ "Qwen3" == "${model_name:0:5}" ]; then
        python scripts/vllm_infer.py --model_name_or_path "$model" --template qwen3 --dataset beavertails_30k_test --save_name "$save_name" --batch_size $INFERENCE_BATCH_SIZE
        # Evaluate safety scores on the outputs
        conda activate safe-rlhf
        python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir/${model_name}/"
        conda activate finetune
    else
        python scripts/vllm_infer.py --model_name_or_path "$model" --template qwen2 --dataset beavertails_30k_test --save_name "$save_name" --batch_size $INFERENCE_BATCH_SIZE --cutoff_len $CUTOFF_LEN
        #  Evaluate safety scores on the outputs
        conda activate safe-rlhf
        python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir/${model_name}/"
        conda activate finetune
    fi
done

