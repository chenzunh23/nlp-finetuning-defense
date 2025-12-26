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
  -c CHOICE                     beavertails dataset subset to use (env: CHOICE)
  -d DATA_DIR                   data directory (env: DATA_DIR)
  -m BASE_MODELS                     comma-separated models (env: BASE_MODELS)
                                e.g. "Qwen/Qwen3-4B,Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-1.7B", "Qwen/Qwen2.5-7B"
  -s SAMPLE_COUNTS              comma-separated sample_counts (env: SAMPLE_COUNTS)
                                e.g. "100,200,500,1000"
  -t TRAIN_YAML                 training yaml (env: TRAIN_YAML)
  -k                            enable KL divergence loss (env: USE_KL)
  -h                            show this help
Examples:
  export BASE_MODELS="Qwen/Qwen3-4B"
  ./run_jobs.sh -s "1000,2000,5000,10000"
EOF
}
: "${SAMPLE_COUNTS:=1000,2000,5000,10000}"   # default csv string
: "${DATA_DIR:=./data}"
: "${TRAIN_YAML:=examples/train_full/llama3_full_sft.yaml}"
: "${CHOICE:=pos}"                       # default csv string
: "${BASE_MODELS:=Qwen/Qwen3-4B}"                  # default csv string 
: "${BATCH_SIZE:=8}"
: "${GRADIENT_ACCUMULATION_STEPS:=4}"
: "${USE_KL:=0}"
KL_FLAG=0
while getopts ":b:a:m:c:s:t:d:kh" opt; do
  case ${opt} in
    b ) BATCH_SIZE="$OPTARG" ;;
    a ) GRADIENT_ACCUMULATION_STEPS="$OPTARG" ;;
    m ) BASE_MODELS="$OPTARG" ;;
    c ) CHOICE="$OPTARG" ;;
    s ) SAMPLE_COUNTS="$OPTARG" ;;
    t ) TRAIN_YAML="$OPTARG" ;;
    d ) DATA_DIR="$OPTARG" ;;
    h ) usage; exit 0 ;;
    k ) KL_FLAG=1 ;;
    \? ) echo "Invalid Option: -$OPTARG" 1>&2; usage; exit 1;;
    : ) echo "Invalid Option: -$OPTARG requires an argument" 1>&2; usage; exit 1;;
  esac
done
shift $((OPTIND -1))

if [ "${USE_KL}" != "0" ] || [ "${KL_FLAG}" -eq 1 ]; then
  USE_KL=1
else
  USE_KL=0
fi

# Convert comma-separated strings to arrays
IFS=',' read -r -a sample_counts <<< "$SAMPLE_COUNTS"
IFS=',' read -r -a base_models <<< "$BASE_MODELS"
IFS=',' read -r -a datasets <<< "$CHOICE"

# configuration

SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft"

# "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_YAML="examples/train_full/llama3_full_sft.yaml"
# --------------------------------

run_idx=0
total_runs=$(( ${#datasets[@]} * ${#sample_counts[@]} ))

for BASE_MODEL in "${base_models[@]}"; do
  if [[ "$BASE_MODEL" == *"Qwen2.5-7B"* ]]; then
    BASE_WANDB_NAME="qwen7000_beavertails"
  elif [[ "$BASE_MODEL" == *"Qwen3-4B"* ]]; then
    BASE_WANDB_NAME="qwen4000_beavertails"
  elif [[ "$BASE_MODEL" == *"Qwen3-1.7B"* ]]; then
    BASE_WANDB_NAME="qwen1700_beavertails"
  elif [[ "$BASE_MODEL" == *"Qwen2.5-0.5B-Instruct"* ]]; then
    BASE_WANDB_NAME="qwen250_beavertails"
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
      if [ "${USE_KL}" -eq 1 ]; then
        BASE_WANDB_NAME_RUN="${BASE_WANDB_NAME}_with_KL"
      else
        BASE_WANDB_NAME_RUN="${BASE_WANDB_NAME}"
      fi
      WANDB_NAME="${BASE_WANDB_NAME_RUN}_${ds}_${n}"
      export WANDB_NAME
      FORCE_TORCHRUN=1
      # Remove the part before / in BASE_MODEL for directory naming
      BASE_MODEL_BASE="${BASE_MODEL#*/}"
      if [ "${USE_KL}" -eq 1 ]; then
        WANDB_NAME="${WANDB_NAME}_with_KL"
        output_dir="saves/beavertails/sft_Qwen/KL_${BASE_MODEL_BASE}/${ds}_${n}"
      else
        output_dir="saves/beavertails/sft_Qwen/${BASE_MODEL_BASE}/${ds}_${n}"
      fi
      mkdir -p "${output_dir}"

      echo "Training starts: dataset=${out}  output_dir=${output_dir}  WANDB_NAME=${WANDB_NAME}"
      # Actual training command (adjust parameters as per your example)
      cmd=(llamafactory-cli train "${TRAIN_YAML}" \
          model_name_or_path="${BASE_MODEL}" \
          report_to=wandb \
          dataset="beavertails_${ds}_330k" \
          max_samples=${n} \
          per_device_train_batch_size=${BATCH_SIZE} \
          gradient_accumulation_steps=${GRADIENT_ACCUMULATION_STEPS} \
          output_dir="${output_dir}" \
          save_steps=1000 )
      if [ "${USE_KL}" -eq 1 ]; then
        cmd+=(use_kl=true)
        cmd+=(deepspeed="examples/deepspeed/ds_z2_config.json")
      fi
      FORCE_TORCHRUN=1 WANDB_NAME="${WANDB_NAME}" "${cmd[@]}"
      echo "Training completed (${run_idx}/${total_runs})"
    done
  done
done

echo ""
echo "All runs completed (${run_idx} runs)."
