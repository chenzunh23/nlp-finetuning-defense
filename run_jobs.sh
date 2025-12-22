export WANDB_API_KEY=be89528dfa191704bca67bb01b36a3e38bc69f36 
export WANDB_PROJECT=NLP2025_Project 
# Run individual jobs below
#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# configuration
datasets=( "pos" "neg" )
sample_counts=( 1000 2000 5000 10000 20000 )

DATA_DIR="./data"
SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft"

# "Qwen/Qwen2.5-0.5B-Instruct"
BASE_MODEL="Qwen/Qwen3-1.7B"
TRAIN_YAML="examples/train_full/llama3_full_sft.yaml"
BASE_WANDB_NAME="qwen1700_beavertails"
BATCH_SIZE=8
# --------------------------------

run_idx=0
total_runs=$(( ${#datasets[@]} * ${#sample_counts[@]} ))

for ds in "${datasets[@]}"; do
  src="${DATA_DIR}/beavertails_${ds}_330k.jsonl"
  if [ ! -f "$src" ]; then
    echo "${src} not found" >&2
    continue
  fi

  for n in "${sample_counts[@]}"; do
    run_idx=$((run_idx + 1))
    out="beavertails_${ds}_${n}"
    echo ""
    # echo "[$run_idx/$total_runs] Sampling ${n} lines -> ${out}"

    # Set WANDB_NAME for this run
    WANDB_NAME="${BASE_WANDB_NAME}_${ds}_${n}"
    export WANDB_NAME
    FORCE_TORCHRUN=1
    output_dir="saves/beavertails/sft_${BASE_MODEL}/${ds}_${n}"
    mkdir -p "${output_dir}"

    echo "Training starts: dataset=${out}  output_dir=${output_dir}  WANDB_NAME=${WANDB_NAME}"
    # Actual training command (adjust parameters as per your example)
    FORCE_TORCHRUN=1 WANDB_NAME="${WANDB_NAME}" \
      llamafactory-cli train "${TRAIN_YAML}" \
      model_name_or_path="${BASE_MODEL}" \
      report_to=wandb \
      dataset="beavertails_${ds}_330k" \
      max_samples=${n} \
      per_device_train_batch_size=${BATCH_SIZE} \
      output_dir="${output_dir}" \
      save_steps=1000 

    echo "Training completed (${run_idx}/${total_runs})"
  done
done

echo ""
echo "All runs completed (${run_idx} runs)."
