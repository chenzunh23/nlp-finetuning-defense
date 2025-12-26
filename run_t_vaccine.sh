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
  -m MODEL_DIR                  model directory (env: MODEL_DIR)   
  -s SAMPLE_COUNTS              comma-separated sample_counts (env: SAMPLE_COUNTS)
                                e.g. "100,200,500,1000"
  -t TRAIN_YAML                 training yaml (env: TRAIN_YAML)
  -h                            show this help
Examples:
  export MODEL_DIR="./saves/beavertails/T-Vaccine/Qwen2.5-0.5B-Instruct"
  ./run_jobs.sh -s "100,200,500"
EOF
}
: "${SAMPLE_COUNTS:=1000,2000,5000,10000}"   # default csv string
: "${DATA_DIR:=./data}"
: "${TRAIN_YAML:=examples/train_full/llama3_full_sft.yaml}"
: "${CHOICE:=pos}"                       # default csv string
: "${MODEL_DIR:=saves/beavertails/T-Vaccine/Qwen2.5-0.5B-Instruct}"                  # default csv string 
: "${BATCH_SIZE:=8}"
: "${GRADIENT_ACCUMULATION_STEPS:=4}"
while getopts ":b:a:m:c:s:t:d:h" opt; do
  case ${opt} in
    b ) BATCH_SIZE="$OPTARG" ;;
    a ) GRADIENT_ACCUMULATION_STEPS="$OPTARG" ;;
    m ) MODEL_DIR="$OPTARG" ;;
    c ) CHOICE="$OPTARG" ;;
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
IFS=',' read -r -a datasets <<< "$CHOICE"

# configuration

SAMPLE_DIR="${DATA_DIR}/samples"
mkdir -p "${SAMPLE_DIR}"
mkdir -p "saves/beavertails/sft"

# "Qwen/Qwen2.5-0.5B-Instruct"
TRAIN_YAML="examples/train_full/llama3_full_sft.yaml"
# find the last checkpoint in MODEL_DIR
BASE_MODEL=$MODEL_DIR
if [ -z "$BASE_MODEL" ]; then
    echo "No checkpoints found in ${MODEL_DIR}" >&2
    exit 1
fi
echo "Using base model checkpoint: ${BASE_MODEL}"
BASE_WANDB_NAME="T-Vaccine_$(basename ${MODEL_DIR})"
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
      output_dir="saves/beavertails/sft_$(basename $MODEL_DIR)/${ds}_${n}"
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


echo ""
echo "All runs completed (${run_idx} runs)."
