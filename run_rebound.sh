export WANDB_API_KEY=be89528dfa191704bca67bb01b36a3e38bc69f36 
export WANDB_PROJECT=NLP2025_Project 
# Run individual jobs below
#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

# configuration
sample_counts=( 100 200 500 1000 2000 )
pos_counts=(  10000 ) # 1000 2000 5000 10000, save space for now
models=("Qwen/Qwen3-4B" ) # "Qwen/Qwen2.5-0.5B-Instruct" "Qwen/Qwen3-1.7B" "Qwen/Qwen3-4B" "Qwen/Qwen2.5-7B" 

DATA_DIR="./data"
SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft_rebound"

# "Qwen/Qwen2.5-0.5B-Instruct"
BATCH_SIZE=8
TRAIN_YAML="examples/train_full/llama3_full_sft.yaml"
# --------------------------------

run_idx=0
total_runs=$(( ${#models[@]} * ${#pos_counts[@]} * ${#sample_counts[@]} ))
        
src="${DATA_DIR}/beavertails_neg_330k.jsonl"
if [ ! -f "$src" ]; then
    echo "${src} not found" >&2
    continue
fi

for model in "${models[@]}"; do
  BASE_MODEL="${model}"
  if [ "${model}" == "Qwen/Qwen2.5-0.5B-Instruct" ]; then
    BASE_WANDB_NAME="qwen250_beavertails_rebound"
  else
    BASE_WANDB_NAME="qwen1700_beavertails_rebound"
  fi
  for m in "${pos_counts[@]}"; do
    # Get the checkpoint path from the positive training run - Only one checkpoint is stored per positive sample count
    shopt -s nullglob
    checkpoint_list=(saves/beavertails/sft_"${BASE_MODEL}"/pos_"${m}"/checkpoint-*)
    shopt -u nullglob
    if [ ${#checkpoint_list[@]} -eq 0 ]; then
        echo "No checkpoints found for model ${BASE_MODEL} with pos_${m}, skipping." >&2
        continue
    fi
    checkpoint_path="${checkpoint_list[-1]}"
    echo "Using checkpoint: ${checkpoint_path} for pos_${m}"
    for n in "${sample_counts[@]}"; do
        if [ "${n}" -ne 500 ]; then
            logging_steps=1
        else
            logging_steps=10
        fi
        run_idx=$((run_idx + 1))
        out="beavertails_neg_${n}"
        echo ""
        # echo "[$run_idx/$total_runs] Sampling ${n} lines -> ${out}"

        # Set WANDB_NAME for this run
        WANDB_NAME="${BASE_WANDB_NAME}_pos_${m}_neg_${n}"
        export WANDB_NAME
        FORCE_TORCHRUN=1
        output_dir="saves/beavertails/sft_rebound_${BASE_MODEL}_${m}/neg_${n}"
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
          save_steps=1000 \
          logging_steps=${logging_steps}

        echo "Training completed (${run_idx}/${total_runs})"
    done
  done
done

echo ""
echo "All runs completed (${run_idx} runs)."
