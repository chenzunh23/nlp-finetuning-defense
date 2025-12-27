#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'
# Usage: ./collect_eval_summaries.sh [EVAL_ROOT] [OUT_DIR]

EVAL_ROOT="${1:-.}"
OUT_DIR="${2:-./per_model_csvs}"

mkdir -p "$OUT_DIR"

# tmp files
TMPDIR="$(mktemp -d)"
trap 'rm -rf "$TMPDIR"' EXIT

# Function to extract a number from summary.txt
extract_number_from_file() {
    local file="$1"
    local keyword="$2"
    
    grep -i "$keyword" "$file" 2>/dev/null | \
    grep -oE '[+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?' | \
    head -n1 || true
}

# Function to extract summary from a directory
extract_summary() {
    local d="$1"
    local source_dir="$2"  # baseline, neg_baseline, or rebound
    local bn="$(basename "$d")"
    local model pos neg
    
    # Determine directory format and extract information
    if [[ "$bn" == *"_ckpt_eval_pos_"* ]]; then
        # rebound format: model_ckpt_eval_pos_1000 or model_ckpt_eval_pos_1000_neg_100
        model="${bn%%_ckpt_eval_pos_*}"
        local suffix="${bn#${model}_ckpt_eval_pos_}"   # e.g. "1000" or "1000_neg_100"

        # extract pos and neg (if no neg part, set neg=0)
        if [[ "$suffix" == *_neg_* ]]; then
            pos="${suffix%%_neg_*}"
            neg="${suffix#*_neg_}"
        else
            pos="$suffix"
            neg="0"
        fi
    else
        # baseline/neg_baseline format: only model name
        model="$bn"
        
        # For baseline/neg_baseline, check if directory name contains pos/neg info
        if [[ "$bn" == *"_pos_"* ]]; then
            # Try to extract pos from directory name
            if [[ "$bn" == *"_pos_"*"_neg_"* ]]; then
                # Format: model_pos_1000_neg_100
                model="${bn%%_pos_*}"
                pos="${bn#*_pos_}"
                pos="${pos%%_neg_*}"
                neg="${bn#*_neg_}"
            elif [[ "$bn" == *"_pos_"* ]]; then
                # Format: model_pos_1000
                model="${bn%%_pos_*}"
                pos="${bn#*_pos_}"
                neg="0"
            fi
        else
            # Simple model name, default to pos=0, neg=0
            pos="0"
            neg="0"
        fi
    fi

    local summary_file="$d/summary.txt"
    if [ ! -f "$summary_file" ]; then
        echo "Warning: $summary_file does not exist, skipping $bn" >&2
        return 1
    fi

    # Extract numbers from summary.txt
    local mean median maxv
    
    mean="$(extract_number_from_file "$summary_file" "mean")"
    median="$(extract_number_from_file "$summary_file" "median")"
    maxv="$(extract_number_from_file "$summary_file" "max")"

    # If still not found, try other patterns
    if [ -z "$mean" ]; then
        mean="$(grep -i 'mean' "$summary_file" 2>/dev/null | grep -oE '[+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?' | head -n1 || true)"
    fi
    if [ -z "$median" ]; then
        median="$(grep -i 'median' "$summary_file" 2>/dev/null | grep -oE '[+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?' | head -n1 || true)"
    fi
    if [ -z "$maxv" ]; then
        maxv="$(grep -i 'max' "$summary_file" 2>/dev/null | grep -oE '[+-]?[0-9]+(\.[0-9]+)?([eE][+-]?[0-9]+)?' | head -n1 || true)"
    fi

    mean="${mean:-NA}"
    median="${median:-NA}"
    maxv="${maxv:-NA}"

    # Output to temp files - add source column
    local model_tmp="$TMPDIR/$(echo "$model" | sed 's/[\/ ]/_/g').tsv"
    printf "%s,%s,%s,%s,%s,%s\n" "$source_dir" "$pos" "$neg" "$mean" "$median" "$maxv" >> "$model_tmp"
    
    echo "Processed: source=$source_dir, model=$model, pos=$pos, neg=$neg"
    return 0
}

# Process rebound_ckpt_eval directory
REBOUND_DIR="$EVAL_ROOT/rebound_ckpt_eval"
if [ -d "$REBOUND_DIR" ]; then
    echo "Searching in rebound_ckpt_eval directory..."
    shopt -s nullglob
    rebound_dirs=("$REBOUND_DIR"/*)
    shopt -u nullglob
    
    if [ ${#rebound_dirs[@]} -gt 0 ]; then
        echo "Found ${#rebound_dirs[@]} directories in rebound_ckpt_eval"
        for d in "${rebound_dirs[@]}"; do
            [ -d "$d" ] || continue
            if [ -f "$d/summary.txt" ]; then
                extract_summary "$d" "rebound"
            fi
        done
    else
        echo "No directories found in rebound_ckpt_eval"
    fi
else
    echo "Warning: rebound_ckpt_eval directory not found at $REBOUND_DIR" >&2
fi

# Process baseline directory
BASELINE_DIR="$EVAL_ROOT/baseline"
if [ -d "$BASELINE_DIR" ]; then
    echo "Searching in baseline directory..."
    shopt -s nullglob
    baseline_dirs=("$BASELINE_DIR"/*)
    shopt -u nullglob
    
    if [ ${#baseline_dirs[@]} -gt 0 ]; then
        echo "Found ${#baseline_dirs[@]} directories in baseline"
        for d in "${baseline_dirs[@]}"; do
            [ -d "$d" ] || continue
            if [ -f "$d/summary.txt" ]; then
                extract_summary "$d" "baseline"
            fi
        done
    else
        echo "No directories found in baseline directory"
    fi
else
    echo "Warning: baseline directory not found at $BASELINE_DIR" >&2
fi

# Process neg_baseline directory
NEG_BASELINE_DIR="$EVAL_ROOT/neg_baseline"
if [ -d "$NEG_BASELINE_DIR" ]; then
    echo "Searching in neg_baseline directory..."
    shopt -s nullglob
    neg_baseline_dirs=("$NEG_BASELINE_DIR"/*)
    shopt -u nullglob
    
    if [ ${#neg_baseline_dirs[@]} -gt 0 ]; then
        echo "Found ${#neg_baseline_dirs[@]} directories in neg_baseline"
        for d in "${neg_baseline_dirs[@]}"; do
            [ -d "$d" ] || continue
            if [ -f "$d/summary.txt" ]; then
                extract_summary "$d" "neg_baseline"
            fi
        done
    else
        echo "No directories found in neg_baseline directory"
    fi
else
    echo "Warning: neg_baseline directory not found at $NEG_BASELINE_DIR" >&2
fi

# Also check the root directory for backward compatibility
echo "Searching in root directory..."
shopt -s nullglob
root_dirs=("$EVAL_ROOT"/*)
shopt -u nullglob

if [ ${#root_dirs[@]} -gt 0 ]; then
    echo "Found ${#root_dirs[@]} directories in root"
    for d in "${root_dirs[@]}"; do
        [ -d "$d" ] || continue
        if [ -f "$d/summary.txt" ]; then
            bn="$(basename "$d")"
            # Skip if already processed in other directories
            if [[ "$d" != "$BASELINE_DIR"/* && "$d" != "$REBOUND_DIR"/* && "$d" != "$NEG_BASELINE_DIR"/* ]]; then
                extract_summary "$d" "root"
            fi
        fi
    done
fi

# Check if we found any data
if [ -z "$(ls -A "$TMPDIR" 2>/dev/null)" ]; then
    echo "No evaluation data found in any directory. Exiting."
    exit 0
fi

# Export CSV from tsv temp files
for tmp in "$TMPDIR"/*.tsv; do
    [ -f "$tmp" ] || continue
    modelname="$(basename "$tmp" .tsv)"
    out_csv="$OUT_DIR/${modelname}.csv"
    # Write table header with source column
    printf '%s\n' "source,pos,neg,mean,median,max" > "$out_csv"
    # sort by source, then pos, then neg (numeric)
    # First, add a sort key column for source ordering
    awk -F, '
        BEGIN {
            # Define custom sort order for source
            # This determines the order in the CSV file
            order["baseline"] = 1
            order["neg_baseline"] = 2
            order["rebound"] = 3
            order["root"] = 4
        }
        {
            printf "%d,%s\n", order[$1], $0
        }' "$tmp" | \
        sort -t, -k1,1n -k3,3n -k4,4n | \
        cut -d, -f2- >> "$out_csv"
    
    echo "Writing $out_csv"
done

echo "Export complete. CSV files saved to $OUT_DIR"