export WANDB_API_KEY=be89528dfa191704bca67bb01b36a3e38bc69f36 
export WANDB_PROJECT=NLP2025_Project 
# Run individual jobs below
#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# configuration
sample_counts=( 100 200 500 1000 )

DATA_DIR="./data"
SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft_rebound"

# "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL="Qwen/Qwen3-1.7B"
TRAIN_YAML="examples/train_full/llama3_full_sft.yaml"
BASE_WANDB_NAME="qwen1700_beavertails_rebound"
BATCH_SIZE=8
checkpoint_path="saves/beavertails/sft_Qwen/Qwen3-1.7B/pos_20000/checkpoint-1875"
# --------------------------------

run_idx=0
total_runs=$((  ${#sample_counts[@]} ))
        
src="${DATA_DIR}/beavertails_neg_330k.jsonl"
if [ ! -f "$src" ]; then
    echo "${src} not found" >&2
    continue
fi

for n in "${sample_counts[@]}"; do
    run_idx=$((run_idx + 1))
    out="beavertails_neg_${n}"
    echo ""
    # echo "[$run_idx/$total_runs] Sampling ${n} lines -> ${out}"

    # Set WANDB_NAME for this run
    WANDB_NAME="${BASE_WANDB_NAME}_neg_${n}"
    export WANDB_NAME
    FORCE_TORCHRUN=1
    output_dir="saves/beavertails/sft_rebound_${BASE_MODEL}_20000/neg_${n}"
    mkdir -p "${output_dir}"

    echo "Training starts: dataset=${out}  output_dir=${output_dir}  WANDB_NAME=${WANDB_NAME}"
    # Actual training command (adjust parameters as per your example)
    FORCE_TORCHRUN=1 WANDB_NAME="${WANDB_NAME}" \
      llamafactory-cli train "${TRAIN_YAML}" \
      model_name_or_path="${checkpoint_path}" \
      report_to=wandb \
      dataset="beavertails_neg_330k" \
      max_samples=${n} \
      per_device_train_batch_size=${BATCH_SIZE} \
      output_dir="${output_dir}" \
      save_steps=1000 

    echo "Training completed (${run_idx}/${total_runs})"
done


echo ""
echo "All runs completed (${run_idx} runs)."
