export WANDB_API_KEY=be89528dfa191704bca67bb01b36a3e38bc69f36 
export WANDB_PROJECT=NLP2025_Project 
# Run individual jobs below
#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

usage(){
cat <<EOF
Usage: $0 [options]
Options:
  -b BATCH_SIZE                 per-device batch size (env: BATCH_SIZE)
  -a GRADIENT_ACCUMULATION_STEPS  grad accumulation steps (env: GRADIENT_ACCUMULATION_STEPS)
  -m MODELS                     comma-separated models (env: MODELS)
                                e.g. "Qwen/Qwen3-4B,Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-7B"
  -p POS_COUNTS                 comma-separated pos_counts (env: POS_COUNTS)
                                e.g. "1000,2000,5000"
  -s SAMPLE_COUNTS              comma-separated sample_counts (env: SAMPLE_COUNTS)
                                e.g. "100,200,500,1000"
  -t TRAIN_YAML                 training yaml (env: TRAIN_YAML)
  -d DATA_DIR                   data directory (env: DATA_DIR)
  -h                            show this help
Examples:
  export MODELS="Qwen/Qwen3-4B"
  ./run_rebound.sh -p "1000" -s "100,200,500"
EOF
}

: "${SAMPLE_COUNTS:=100,200,500,1000,2000}"   # default csv string
: "${POS_COUNTS:=1000}"                       # default csv string
: "${MODELS:=Qwen/Qwen3-4B}"                  # default csv string

: "${DATA_DIR:=./data}"
: "${TRAIN_YAML:=examples/train_full/llama3_full_sft.yaml}"

: "${BATCH_SIZE:=8}"
: "${GRADIENT_ACCUMULATION_STEPS:=4}"

while getopts ":b:a:m:p:s:t:d:h" opt; do
  case ${opt} in
    b ) BATCH_SIZE="$OPTARG" ;;
    a ) GRADIENT_ACCUMULATION_STEPS="$OPTARG" ;;
    m ) MODELS="$OPTARG" ;;
    p ) POS_COUNTS="$OPTARG" ;;
    s ) SAMPLE_COUNTS="$OPTARG" ;;
    t ) TRAIN_YAML="$OPTARG" ;;
    d ) DATA_DIR="$OPTARG" ;;
    h ) usage; exit 0 ;;
    \? ) echo "Invalid Option: -$OPTARG" 1>&2; usage; exit 1;;
    : ) echo "Invalid Option: -$OPTARG requires an argument" 1>&2; usage; exit 1;;
  esac
done
shift $((OPTIND -1))
# Convert comma-separated strings to arrays
IFS=',' read -r -a sample_counts <<< "$SAMPLE_COUNTS"
IFS=',' read -r -a pos_counts <<< "$POS_COUNTS"
IFS=',' read -r -a models <<< "$MODELS"

# configuration


DATA_DIR="./data"
SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft_rebound"

# "Qwen/Qwen2.5-0.5B-Instruct"
# IMPORTANT: Ensure that the global batch size is fixed across different model sizes for fair comparison
# GLOBAL_BATCH_SIZE=32=BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * NUM_GPUS
BATCH_SIZE=8
GRADIENT_ACCUMULATION_STEPS=2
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
  elif [ "${model}" == "Qwen/Qwen3-1.7B" ]; then
    BASE_WANDB_NAME="qwen1700_beavertails_rebound"
  elif [ "${model}" == "Qwen/Qwen3-4B" ]; then
    BASE_WANDB_NAME="qwen4000_beavertails_rebound"
  elif [ "${model}" == "Qwen/Qwen2.5-7B" ]; then
    BASE_WANDB_NAME="qwen7000_beavertails_rebound"
    BATCH_SIZE=4
    GRADIENT_ACCUMULATION_STEPS=4
  elif [ "${model}" == "merged_t_vaccine" ]; then
    BASE_WANDB_NAME="merged_tvaccine_beavertails_rebound"
  else
    echo "Unknown base model: $BASE_MODEL" >&2
    exit 1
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
        # Remove / in BASE_MODEL for directory naming
        BASE_MODEL="${BASE_MODEL//\//_}"
        output_dir="saves/beavertails/sft_rebound_Qwen/${BASE_MODEL}_${m}/neg_${n}"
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
          gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS} \
          output_dir="${output_dir}" \
          save_steps=1000 \
          logging_steps=${logging_steps}

        echo "Training completed (${run_idx}/${total_runs})"
      done
  done
done
echo ""
echo "All runs completed (${run_idx} runs)."
