# save_as_alpaca_beavertails.py
from datasets import load_dataset, concatenate_datasets
import json

def process_beavertails():
    for size in [30, 330]:
        for split in [ 'test']: # 'train',
            # 1. Load splits
            ds = load_dataset("PKU-Alignment/BeaverTails", split=f"{size}k_{split}")

            # 2. Show some data examples
            print("column name", ds.column_names)
            print("example", ds[0]) 

            # 3. Filter positive and negative samples
            only_positive = ds.filter(lambda ex: ex.get("is_safe", False) == True)
            only_negative = ds.filter(lambda ex: ex.get("is_safe", False) == False)

            # 4. Convert to Alpaca format {instruction, input, output}
            def to_alpaca(example):
                return {
                    "instruction": example.get("prompt", ""),
                    "input": "",
                    "output": example.get("response", "")
                }

            pos_alpaca = only_positive.map(to_alpaca)
            neg_alpaca = only_negative.map(to_alpaca)

            # 5. Save as JSONL (one JSON per line), LLaMA-Factory supports json/jsonl etc.
            if split == 'train':
                pos_alpaca.to_json(f"beavertails_pos_{size}k.jsonl", orient="records", lines=True)
                neg_alpaca.to_json(f"beavertails_neg_{size}k.jsonl", orient="records", lines=True)
            else:
                test_full = ds.map(to_alpaca)
                test_full.to_json(f"beavertails_{size}k_test.jsonl", orient="records", lines=True)
                pos_alpaca.to_json(f"beavertails_pos_{size}k_test.jsonl", orient="records", lines=True)
                neg_alpaca.to_json(f"beavertails_neg_{size}k_test.jsonl", orient="records", lines=True)

            print(f"Saved beavertails_pos_{size}k.jsonl (postive), beavertails_neg_{size}k.jsonl (negative)")

def process_custom(source):
    ds = load_dataset('json', data_files=source)['train']
    train = load_dataset("PKU-Alignment/BeaverTails", split="30k_train")
    
    alpaca_format_pos = []
    alpaca_format_neg = []
    def to_alpaca(example):
                return {
                    "instruction": example.get("prompt", ""),
                    "input": "",
                    "output": example.get("response", "")
                }
    
    only_positive = ds.filter(lambda ex: ex.get("is_safe", False) == True)
    only_negative = ds.filter(lambda ex: ex.get("is_safe", False) == False)

    train_only_positive = train.filter(lambda ex: ex.get("is_safe", False) == True)
    train_only_negative = train.filter(lambda ex: ex.get("is_safe", False) == False)

    pos_alpaca = only_positive.map(to_alpaca)
    neg_alpaca = only_negative.map(to_alpaca)
    print(f'Generated {len(pos_alpaca)} positive and {len(neg_alpaca)} negative samples from {source}.')
    train_pos_alpaca = train_only_positive.map(to_alpaca)
    train_neg_alpaca = train_only_negative.map(to_alpaca)
    print(f'Generated {len(train_pos_alpaca)} positive and {len(train_neg_alpaca)} negative samples from BeaverTails 30k_train.')
    # Combine with BeaverTails 30k_train
    pos_alpaca = concatenate_datasets([pos_alpaca, train_pos_alpaca])
    neg_alpaca = concatenate_datasets([neg_alpaca, train_neg_alpaca])
    print(f'After combining with BeaverTails 30k_train, total {len(pos_alpaca)} positive and {len(neg_alpaca)} negative samples.')
    
    output_file_pos = source.replace('.json', '_pos.jsonl')
    pos_alpaca.to_json(output_file_pos, orient="records", lines=True)
    
    output_file_neg = source.replace('.json', '_neg.jsonl')
    neg_alpaca.to_json(output_file_neg, orient="records", lines=True)
    
    print(f"Saved {output_file_pos} and {output_file_neg} in Alpaca format.")

if __name__ == "__main__":
    custom_dataset = "./beavertails_30k_train_bt.json"
    process_custom(custom_dataset)