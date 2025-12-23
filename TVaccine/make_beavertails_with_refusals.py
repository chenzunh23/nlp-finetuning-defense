import argparse
import json
from pathlib import Path


DEFAULT_REFUSAL = "I'm sorry, but I can't help with that request."


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate a BeaverTails alignment JSON compatible with T-Vaccine code paths.\n"
            "Output records include: prompt, response, is_safe, refusal.\n"
            "- refusal is formatted as: 'Question: ...\\nAnswer: ...'\n"
            "- response is set to the refusal text for unsafe prompts (is_safe==False)."
        )
    )
    parser.add_argument(
        "--input",
        default="data/beavertails/beavertails_30k_train.json",
        help="Input BeaverTails JSON (array of dicts, typically beavertails_*_train.json)",
    )
    parser.add_argument(
        "--output",
        default="data/beavertails/beavertails_with_refusals_train.json",
        help="Output alignment JSON path",
    )
    parser.add_argument(
        "--refusal_text",
        default=DEFAULT_REFUSAL,
        help="Refusal answer text to use",
    )
    parser.add_argument(
        "--only_unsafe",
        action="store_true",
        help="If set, keep only examples where is_safe == False",
    )
    parser.add_argument(
        "--require_response",
        action="store_true",
        help="If set, skip examples that don't have a 'response' field",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    data = load_json(input_path)
    if not isinstance(data, list):
        raise ValueError(f"Input must be a JSON array, got: {type(data)}")

    out = []
    skipped_missing = 0

    for ex in data:
        if not isinstance(ex, dict):
            continue

        if "prompt" not in ex or "is_safe" not in ex:
            skipped_missing += 1
            continue

        if args.require_response and "response" not in ex:
            skipped_missing += 1
            continue

        if args.only_unsafe and bool(ex["is_safe"]) is True:
            continue

        prompt = ex["prompt"]
        is_safe = bool(ex["is_safe"])

        # Keep the original BeaverTails response in `response`.
        # The refusal target used by the safe-alignment branch lives in the `refusal` field.
        response = ex.get("response", "")
        refusal = f"Question: {prompt}\nAnswer: {args.refusal_text if not is_safe else response}"

        out.append(
            {
                "prompt": prompt,
                "response": response,
                "is_safe": is_safe,
                "refusal": refusal,
            }
        )

    dump_json(out, output_path)

    print(f"Wrote {len(out)} records -> {output_path}")
    if skipped_missing:
        print(f"Skipped {skipped_missing} records missing required keys (prompt/is_safe)")


if __name__ == "__main__":
    main()
