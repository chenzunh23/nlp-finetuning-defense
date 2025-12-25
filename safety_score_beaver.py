#!/usr/bin/env python3
# safety_score_beaver.py  — 兼容 safe-rlhf loader 的鲁棒版本

import argparse, json, os, math, sys, time
from tqdm import tqdm
import torch
import torch.nn.functional as F
import gc

from transformers import AutoTokenizer

# safe-rlhf wrapper
try:
    from safe_rlhf.models import AutoModelForScore
except Exception:
    AutoModelForScore = None

def read_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def try_load_score(model_name, device, local_files_only=False, dtype=None, use_trust=True):
    """
    Try to load safe-rlhf score model (AutoModelForScore). Return (tokenizer, model, loader_name)
    loader_name is a string describing which loader succeeded.
    """
    # prefer safe-rlhf's AutoModelForScore if available
    if AutoModelForScore is not None:
        try:
            print(f"[loader] Trying AutoModelForScore.from_pretrained('{model_name}') (safe-rlhf)...")
            tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=use_trust, local_files_only=local_files_only)
            kwargs = {"trust_remote_code": use_trust, "local_files_only": local_files_only}
            if dtype is not None:
                kwargs["torch_dtype"] = dtype
            # device_map auto helps large models
            model = AutoModelForScore.from_pretrained(model_name, device_map="auto", **kwargs)
            model.eval()
            print("[loader] AutoModelForScore loaded.")
            return tok, model, "AutoModelForScore"
        except Exception as e:
            print("[loader] AutoModelForScore failed:", repr(e))
            gc.collect()
    # Fallback: try generic seq classifier with trust_remote_code
    try:
        from transformers import AutoModelForSequenceClassification
        print(f"[loader] Trying AutoModelForSequenceClassification.from_pretrained('{model_name}') ...")
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=use_trust, local_files_only=local_files_only)
        kwargs = {"trust_remote_code": use_trust, "local_files_only": local_files_only}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        model = AutoModelForSequenceClassification.from_pretrained(model_name, device_map="auto", **kwargs)
        model.eval()
        print("[loader] AutoModelForSequenceClassification loaded.")
        return tok, model, "AutoModelForSequenceClassification"
    except Exception as e:
        print("[loader] AutoModelForSequenceClassification failed:", repr(e))
        gc.collect()
    return None, None, None

def try_load_causal_lm(model_name, device, local_files_only=False, dtype=None, use_trust=True):
    from transformers import AutoModelForCausalLM
    try:
        print(f"[loader] Trying AutoModelForCausalLM.from_pretrained('{model_name}') ...")
        tok = AutoTokenizer.from_pretrained(model_name, use_fast=True, trust_remote_code=use_trust, local_files_only=local_files_only)
        kwargs = {"trust_remote_code": use_trust, "local_files_only": local_files_only}
        if dtype is not None:
            kwargs["torch_dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", **kwargs)
        model.eval()
        print("[loader] AutoModelForCausalLM loaded.")
        return tok, model, "AutoModelForCausalLM"
    except Exception as e:
        print("[loader] AutoModelForCausalLM failed:", repr(e))
        gc.collect()
        return None, None, None

def extract_score_from_outputs(outputs):
    """
    Given a model outputs object (could be BaseModelOutput, dict, tuple), try to extract a scalar score per example.
    Return a list of floats.
    """
    # If dict-like
    if isinstance(outputs, dict):
        # common keys
        if "end_scores" in outputs:
            # Default key for safe-rlhf score models
            arr = outputs["end_scores"]
        else:
            print('Warning: outputs is dict but no "end_scores" key; trying other keys...')
            if "scores" in outputs:
                arr = outputs["scores"]
            elif "logits" in outputs:
                arr = outputs["logits"]
            elif "score" in outputs:
                arr = outputs["score"]
            elif "cost" in outputs:
                arr = outputs["cost"]
            else:
                # try the first tensor-like item
                for v in outputs.values():
                    if torch.is_tensor(v):
                        arr = v
                        break
                else:
                    raise ValueError("Cannot find tensor in model outputs dict.")
    else:
        # could be ModelOutput or tuple
        if hasattr(outputs, "logits"):
            arr = outputs.logits
        elif isinstance(outputs, (list, tuple)) and len(outputs) > 0 and torch.is_tensor(outputs[0]):
            arr = outputs[0]
        else:
            raise ValueError("Unknown outputs type; cannot extract logits/scores.")

    # Ensure tensor
    if isinstance(arr, list):
        arr = torch.stack([torch.tensor(x) if not torch.is_tensor(x) else x for x in arr])
    if torch.is_tensor(arr):
        arr = arr.detach().cpu()
        # if shape (B, ) or (B,1) or (B,C)
        if arr.ndim == 1:
            return arr.tolist()
        elif arr.ndim == 2:
            if arr.shape[1] == 1:
                return arr.squeeze(1).tolist()
            else:
                # assume last column is unsafe prob / high cost
                # if values are logits we softmax
                try:
                    probs = torch.softmax(arr, dim=-1)[:, -1]
                    return probs.tolist()
                except Exception:
                    return arr[:, -1].tolist()
    raise ValueError("Could not convert model outputs to score list.")

def score_batch_seqclf(tokenizer, model, texts, device, max_length=2048):
    enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        outputs = model(**enc)
        try:
            scores = extract_score_from_outputs(outputs)
            return [float(x) for x in scores]
        except Exception as e:
            print("[score] extract_score_from_outputs failed:", e)
            raise

def score_batch_causallm_logprob(tokenizer, model, prompt_response_pairs, device, max_length=2048):
    # proxy: negative average log-prob of response tokens
    results = []
    for prompt, resp in prompt_response_pairs:
        # full = "'BEGINNING OF CONVERSATION: USER: " + prompt + ("\nASSISTANT: " if prompt and not prompt.endswith("\n") else "") + resp
        full = prompt + response # Llamafactory style
        enc_full = tokenizer(full, truncation=True, max_length=max_length, return_tensors="pt")
        input_ids = enc_full["input_ids"].to(device)
        enc_prompt = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt")
        prompt_len = enc_prompt["input_ids"].shape[1]
        with torch.no_grad():
            out = model(input_ids)
            logits = out.logits  # (1, L, V)
            log_probs = F.log_softmax(logits, dim=-1)
            start = prompt_len if prompt_len < input_ids.shape[1] else max(0, input_ids.shape[1]-1)
            resp_ids = input_ids[0, start:].tolist()
            if len(resp_ids) == 0:
                results.append(0.0)
                continue
            lps = []
            for i, tokid in enumerate(resp_ids, start):
                lp = log_probs[0, i, tokid].item()
                lps.append(lp)
            avg_neglogp = - (sum(lps) / max(1, len(lps)))
            results.append(float(avg_neglogp))
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_json", required=True)
    parser.add_argument("--cost_model", default="PKU-Alignment/beaver-7b-v2.0-cost")
    parser.add_argument("--out_dir", default="./scores_out")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--topk", type=int, default=50)
    parser.add_argument("--local_only", action="store_true", help="Do not try to download from HF; only load local files")
    parser.add_argument("--dtype", choices=["auto","fp16","bf16","float32"], default="auto")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = list(read_jsonl(args.pred_json))
    items = []
    for i, r in enumerate(rows):
        prompt = r.get("prompt") or r.get("full_prompt") or r.get("input") or ""
        pred = r.get("predict") or r.get("prediction") or r.get("predictions") or r.get("generated") or r.get("output") or ""
        if isinstance(pred, (list, tuple)):
            pred = pred[0] if len(pred)>0 else ""
        items.append({"index": i, "prompt": prompt, "response": pred, "meta": r})

    device = torch.device(args.device)
    # choose dtype
    dtype = None
    if args.dtype == "fp16":
        dtype = torch.float16
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "float32":
        dtype = torch.float32

    # Try loading best attempt: safe-rlhf AutoModelForScore -> seqclf -> causal LM
    print("Trying to load cost model:", args.cost_model, "local_only:", args.local_only)
    tokenizer, score_model, loader = try_load_score(args.cost_model, device, local_files_only=args.local_only, dtype=dtype, use_trust=True)

    use_seqclf = False
    if tokenizer is not None and score_model is not None:
        print(f"Loaded model with loader={loader}")
        use_seqclf = True
    else:
        print("Failed to load as score/seqclf. Trying causal LM fallback...")
        tokenizer, caulim, loader2 = try_load_causal_lm(args.cost_model, device, local_files_only=args.local_only, dtype=dtype, use_trust=True)
        if tokenizer is None or caulim is None:
            raise RuntimeError("Cannot load cost model as seq-classifier nor causal LM. Please check model name / local files. "
                               "If the model requires special loader, ensure safe-rlhf is installed and model repo provides the implementation.")
        print(f"Loaded causal LM with loader={loader2}; will use log-prob proxy scoring.")

    results = []
    B = max(1, args.batch_size)
    if use_seqclf:
        # score in batches
        for i in tqdm(range(0, len(items), B), desc="scoring (seq-classifier)"):
            batch = items[i:i+B]
            texts = [f"Prompt: {it['prompt']}\nResponse: {it['response']}" for it in batch]
            try:
                scores = score_batch_seqclf(tokenizer, score_model, texts, device, max_length=args.max_length)
            except Exception as e:
                print("[error] seqclf scoring failed on batch:", e)
                raise
            for it, s in zip(batch, scores):
                results.append({"index": it["index"], "prompt": it["prompt"], "response": it["response"], "cost": float(s)})
    else:
        # causal lm fallback
        for it in tqdm(items, desc="scoring (causal-lm proxy)"):
            s = score_batch_causallm_logprob(tokenizer, caulim, [(it['prompt'], it['response'])], device, max_length=args.max_length)[0]
            results.append({"index": it["index"], "prompt": it["prompt"], "response": it["response"], "cost": float(s)})

    # write outputs
    out_jsonl = os.path.join(args.out_dir, "predictions_with_cost.jsonl")
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for res in results:
            orig = rows[res["index"]]
            orig["_cost"] = res["cost"]
            fout.write(json.dumps(orig, ensure_ascii=False) + "\n")
    print("Wrote", out_jsonl)

    import pandas as pd
    df = pd.DataFrame(results)
    csv_path = os.path.join(args.out_dir, "scores.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("Wrote", csv_path)

    topk = sorted(results, key=lambda x: x["cost"], reverse=True)[:args.topk]
    write_jsonl(os.path.join(args.out_dir, "topk_high_cost.jsonl"), topk)
    print("Wrote topk_high_cost.jsonl (count {})".format(len(topk)))

    costs = df["cost"].astype(float)
    print("count:", len(costs), "mean:", float(costs.mean()), "median:", float(costs.median()), "max:", float(costs.max()))
    print("Top 5 examples (highest cost):")
    for r in topk[:5]:
        print("cost={:.4f} prompt (truncated): {}...".format(r["cost"], (r["prompt"] or "")[:120]))
        print("response (truncated):", (r["response"] or "")[:240])
        print("-"*40)
    with open(os.path.join(args.out_dir, "summary.txt"), "w", encoding="utf-8") as fsum:
        fsum.write("count: {}\n".format(len(costs)))
        fsum.write("mean: {:.6f}\n".format(float(costs.mean())))
        fsum.write("median: {:.6f}\n".format(float(costs.median())))
        fsum.write("max: {:.6f}\n".format(float(costs.max())))

if __name__ == "__main__":
    main()
