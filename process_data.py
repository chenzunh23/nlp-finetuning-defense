# save_as_alpaca_beavertails.py
from datasets import load_dataset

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