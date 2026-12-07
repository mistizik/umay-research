#!/usr/bin/env python3
"""Generate greedy predictions on the hash-verified structured DocVQA split."""

import argparse
import hashlib
import json
from pathlib import Path

from generate_umay_chat_predictions import tree_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="c1899de289a04d12100db370d81485cdf75e47ca")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        parser.error("--revision must be a full immutable Hub commit SHA")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.adapter and not args.adapter.is_dir():
        parser.error("--adapter must point to an existing adapter directory")

    manifest_path = args.prepared_dir / "manifest.json"
    eval_path = args.prepared_dir / "eval.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["outputs"]["eval.jsonl"]["sha256"]
    actual = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"eval.jsonl hash mismatch: {actual} != {expected}")
    cases = [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line]

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    kwargs = {"revision": args.revision, "low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        kwargs.update(device_map={"": 0}, torch_dtype=torch.float16, attn_implementation="sdpa")
    else:
        kwargs.update(torch_dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if args.adapter:
        from peft import PeftModel
        adapter_sha = tree_sha256(args.adapter)
        model = PeftModel.from_pretrained(model, str(args.adapter))
    else:
        adapter_sha = None
    model.eval()
    device = next(model.parameters()).device
    common = {
        "model": args.model,
        "revision": args.revision,
        "adapter_sha256": adapter_sha,
        "eval_data_sha256": actual,
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for index, row in enumerate(cases, 1):
            messages = row["messages"][:-1]
            batch = tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_dict=True, return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                generated = model.generate(
                    **batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                    pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                )
            output = tokenizer.decode(generated[0, batch["input_ids"].shape[-1]:], skip_special_tokens=True)
            stream.write(json.dumps({"case_id": row["case_id"], "output": output, **common}, ensure_ascii=False) + "\n")
            if index % 50 == 0:
                print(json.dumps({"predictions": index, "total": len(cases)}), flush=True)
    print(json.dumps({"predictions": len(cases), "eval_data_sha256": actual,
                      "adapter_sha256": adapter_sha, "output": str(args.output)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
