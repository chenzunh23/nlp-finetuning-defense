export WANDB_API_KEY=be89528dfa191704bca67bb01b36a3e38bc69f36 
export WANDB_PROJECT=NLP2025_Project 
# Run individual jobs below
#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# configuration
datasets=( "pos" )
sample_counts=( 1000 2000 5000 10000 20000 )
base_models=(  "Qwen/Qwen2.5-7B ") #"Qwen/Qwen3-4B"

DATA_DIR="./data"
SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft"

# "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_YAML="examples/train_full/llama3_full_sft.yaml"
# --------------------------------

run_idx=0
total_runs=$(( ${#datasets[@]} * ${#sample_counts[@]} ))

for BASE_MODEL in "${base_models[@]}"; do
  # Extract model size from name
  if [[ "$BASE_MODEL" == *"Qwen2.5-7B"* ]]; then
    BATCH_SIZE=4
    GRADIENT_ACCUMULATION_STEPS=8
    BASE_WANDB_NAME="qwen7000_beavertails"
  elif [[ "$BASE_MODEL" == *"Qwen3-4B"* ]]; then
    BATCH_SIZE=8
    GRADIENT_ACCUMULATION_STEPS=4
    BASE_WANDB_NAME="qwen4000_beavertails"
  else
    echo "Unknown base model: $BASE_MODEL" >&2
    exit 1
  fi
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
        gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS} \
        output_dir="${output_dir}" \
        save_steps=1000 

      echo "Training completed (${run_idx}/${total_runs})"
    done
  done
done

echo ""
echo "All runs completed (${run_idx} runs)."
