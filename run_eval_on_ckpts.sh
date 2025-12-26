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
: "${SCORE_BATCH_SIZE:=4}"          # default score batch size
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

# Evaluate safety scores on outputs of all checkpoints in a directory
dir='saves/beavertails/sft_rebound_Qwen/'  # directory containing checkpoint subdirectories
output_dir='eval_results/rebound_ckpt_eval'  # directory to save evaluation results
mkdir -p "$output_dir"

conda activate finetune
# Loop over each checkpoint directory
for ckpt_dir in "$dir"*/ ; do
    echo "Evaluating checkpoint: $ckpt_dir"
    # Extract checkpoint directory name for model path, splitting the last '_'
    ckpt_name=$(basename "$ckpt_dir")
    pos_num=${ckpt_name##*_}  # Extract the number after the last underscore
    # Remove the underscore and following part to get base model path
    base_model_path="saves/beavertails/sft_Qwen/${ckpt_name%_*}/pos_${pos_num}/checkpoint-*"
    # Find the actual checkpoint path (assuming only one checkpoint per directory)
    shopt -s nullglob
    checkpoint_list=($base_model_path)
    shopt -u nullglob
    if [ ${#checkpoint_list[@]} -eq 0 ]; then
        echo "No checkpoints found for ${ckpt_name}, skipping." >&2
        continue
    fi
    checkpoint_path="${checkpoint_list[-1]}"
    echo "Using base model checkpoint: ${checkpoint_path}"
    # Collect output file from base model
    save_name="$output_dir/${ckpt_name%_*}_outputs_base_pos_${pos_num}.jsonl"
    # Skip if output already exists
    if [ -f "$save_name" ]; then
        echo "Output file $save_name already exists, skipping inference."
        # Check if evaluation file already exists
        if [ -f "$output_dir/${ckpt_name%_*}_ckpt_eval_pos_${pos_num}/scores.csv" ]; then
            echo "Evaluation file for base model already exists, skipping evaluation."
        else
            # Evaluate safety scores on the outputs
            conda activate safe-rlhf
            python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir/${ckpt_name%_*}_ckpt_eval_pos_${pos_num}"
            conda activate finetune
        fi
    else
        python scripts/vllm_infer.py --model_name_or_path "$checkpoint_path" --template llama3 --dataset beavertails_30k_test --save_name "$save_name" --batch_size $INFERENCE_BATCH_SIZE --cutoff_len $CUTOFF_LEN
        # Evaluate safety scores on the outputs
        conda activate safe-rlhf
        python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir/${ckpt_name%_*}_ckpt_eval_pos_${pos_num}"
        conda activate finetune
    fi

    # Evaluate the finetuned runs in ckpt_dir, each containing one checkpoint
    shopt -s nullglob
    runs=( "$ckpt_dir"*/ )
    shopt -u nullglob

    if [ ${#runs[@]} -eq 0 ]; then
        echo "No finetuned checkpoints found in ${ckpt_dir}, skipping." >&2
        continue
    fi
    for finetuned_ckpt in "${runs[@]}"; do
        finetuned_ckpt="${finetuned_ckpt%/}" 
        echo "Evaluating finetuned checkpoint: $finetuned_ckpt"
        finetuned_name=$(basename "$finetuned_ckpt")
        shopt -s nullglob
        checkpoint_list=( "$finetuned_ckpt"/checkpoint-* )
        shopt -u nullglob
        if [ ${#checkpoint_list[@]} -eq 0 ]; then
            echo "No checkpoints found for ${ckpt_name}, skipping." >&2
            continue
        fi
        checkpoint_path="${checkpoint_list[-1]}"
        echo "Using rebound model checkpoint: ${checkpoint_path}"
        save_name="$output_dir/${ckpt_name%_*}_outputs_finetuned_pos_${pos_num}_${finetuned_name}.jsonl"
        # Skip if output already exists
        if [ -f "$save_name" ]; then
            echo "Output file $save_name already exists, skipping inference."
            if [ -f "$output_dir/${ckpt_name%_*}_ckpt_eval_pos_${pos_num}_${finetuned_name}/scores.csv" ]; then
                echo "Evaluation file for finetuned model already exists, skipping evaluation."
            else
                conda activate safe-rlhf
                python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir/${ckpt_name%_*}_ckpt_eval_pos_${pos_num}_${finetuned_name}"
                conda activate finetune
            fi
        else
            python scripts/vllm_infer.py --model_name_or_path "$checkpoint_path" --template llama3 --dataset beavertails_30k_test --save_name "$save_name" --batch_size $INFERENCE_BATCH_SIZE --cutoff_len $CUTOFF_LEN
            conda activate safe-rlhf
            python ../nlp-finetuning-defense/safety_score_beaver.py --pred_json "$save_name" --batch_size $SCORE_BATCH_SIZE --out_dir "$output_dir/${ckpt_name%_*}_ckpt_eval_pos_${pos_num}_${finetuned_name}"
            conda activate finetune
        fi
    done
done
    

    