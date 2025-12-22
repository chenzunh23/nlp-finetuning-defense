# save_as_alpaca_beavertails.py
from datasets import load_dataset

for size in [30, 330]:
    # 1. 加载（train split 为例）
    ds = load_dataset("PKU-Alignment/BeaverTails", split=f"{size}k_train")

    # 2. 看看列名与第一个样本，确认字段（推荐先运行一次观察）
    print("column name", ds.column_names)
    print("example", ds[0])   # 你会看到 prompt, response, category(dict), is_safe(bool) 等

    # 3. 过滤：只要正面（is_safe == True）或只要负面（is_safe == False）
    only_positive = ds.filter(lambda ex: ex.get("is_safe", False) == True)
    only_negative = ds.filter(lambda ex: ex.get("is_safe", False) == False)

    # 4. 转成 Alpaca 格式 {instruction, input, output}
    def to_alpaca(example):
        return {
            "instruction": example.get("prompt", ""),  # 在 BeaverTails 中 prompt 字段是问题
            "input": "",                                # 没有额外 input 的话留空字符串
            "output": example.get("response", "")      # BeaverTails 中 response 是参考答案
        }

    pos_alpaca = only_positive.map(to_alpaca)
    neg_alpaca = only_negative.map(to_alpaca)

    # 5. 存成 JSONL（每行一个 JSON），LLaMA-Factory 支持 json/jsonl 等
    pos_alpaca.to_json(f"beavertails_pos_{size}k.jsonl", orient="records", lines=True)
    neg_alpaca.to_json(f"beavertails_neg_{size}k.jsonl", orient="records", lines=True)

    print(f"Saved beavertails_pos_{size}k.jsonl (postive), beavertails_neg_{size}k.jsonl (negative)")