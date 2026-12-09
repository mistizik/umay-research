#!/usr/bin/env python3
"""Generate reproducible greedy outputs for the Umay chat smoke cases."""

import argparse
import hashlib
import json
from pathlib import Path


QWEN_4B_MODEL = "Qwen/Qwen3.5-4B-Base"
QWEN_4B_REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
QWEN_4B_STOP_IDS = [248044, 248046]  # End of text and end of assistant turn for this revision.


def model_load_configuration(model, revision, *, qwen_nf4, torch, transformers):
    """Return matching loading settings for both comparison arms."""
    kwargs = {"revision": revision, "low_cpu_mem_usage": True}
    if qwen_nf4:
        if (model, revision.lower()) != (QWEN_4B_MODEL, QWEN_4B_REVISION):
            raise ValueError("--qwen-nf4 requires the pinned Qwen3.5-4B-Base model and revision")
        if not torch.cuda.is_available():
            raise ValueError("--qwen-nf4 requires CUDA")
        kwargs.update(
            device_map={"": "cuda:0"},
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
            quantization_config=transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
        return transformers.Qwen3_5ForCausalLM, kwargs
    if torch.cuda.is_available():
        kwargs.update(device_map="auto", torch_dtype=torch.float16, attn_implementation="sdpa")
    else:
        kwargs.update(torch_dtype=torch.float32)
    return transformers.AutoModelForCausalLM, kwargs


def validate_qwen_adapter_metadata(config):
    if (config.get("base_model_name_or_path") != QWEN_4B_MODEL or
            config.get("revision") not in (None, QWEN_4B_REVISION)):
        raise ValueError("--qwen-nf4 adapter metadata does not match the pinned base model")


def tree_sha256(path):
    root = Path(path)
    digest = hashlib.sha256()
    for item in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = item.relative_to(root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        digest.update(bytes.fromhex(hashlib.sha256(item.read_bytes()).hexdigest()))
    return digest.hexdigest()


def input_messages(row):
    if "messages" in row:
        messages = row["messages"]
        return messages[:-1] if messages and messages[-1].get("role") == "assistant" else messages
    return [{"role": "system", "content": row["system"]},
            {"role": "user", "content": row["user"]}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hugging Face model ID")
    parser.add_argument("--revision", required=True, help="Immutable Hub commit SHA")
    parser.add_argument("--adapter", type=Path, help="Optional local PEFT adapter")
    parser.add_argument("--cases", type=Path, default=Path("benchmarks/umay-chat-smoke-v0.1.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--disable-thinking", action="store_true", help="Pass enable_thinking=False to a compatible chat template")
    parser.add_argument("--qwen-nf4", action="store_true", help="Use explicit CUDA:0 NF4 for the pinned Qwen3.5-4B-Base in both arms")
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        parser.error("--revision must be a full 40-character immutable commit SHA")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.adapter and not args.adapter.is_dir():
        parser.error("--adapter must point to an existing local directory")

    import torch
    import transformers

    try:
        loader, load_kwargs = model_load_configuration(
            args.model, args.revision, qwen_nf4=args.qwen_nf4, torch=torch, transformers=transformers)
        if args.qwen_nf4 and args.adapter:
            validate_qwen_adapter_metadata(json.loads(
                (args.adapter / "adapter_config.json").read_text(encoding="utf-8")))
    except (ValueError, OSError) as error:
        parser.error(str(error))
    cases = [json.loads(line) for line in args.cases.read_text(encoding="utf-8").splitlines() if line]
    # Both arms use the same tokenizer and template, not an adapter-local copy.
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    stop_ids = tokenizer.eos_token_id
    if args.qwen_nf4:
        stop_ids = [stop_ids, tokenizer.convert_tokens_to_ids("<|im_end|>")]
        if stop_ids != QWEN_4B_STOP_IDS:
            parser.error("pinned Qwen EOS or assistant end token differs")
    model = loader.from_pretrained(args.model, **load_kwargs)
    if not torch.cuda.is_available():
        model.to("cpu")
    adapter_hash = None
    if args.adapter:
        from peft import PeftModel
        adapter_hash = tree_sha256(args.adapter)
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()
    device = (model.get_input_embeddings().weight.device if args.qwen_nf4
              else next(model.parameters()).device)
    common = {
        "model": args.model,
        "revision": args.revision,
        "adapter_sha256": adapter_hash,
        "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "disable_thinking": args.disable_thinking,
    }
    if args.qwen_nf4:
        common["inference_mode"] = "qwen_nf4_double_quant_bfloat16_cuda0_sdpa"
        common["eos_token_ids"] = stop_ids
        common["chat_template_sha256"] = hashlib.sha256(
            json.dumps(tokenizer.chat_template, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        common["runtime"] = {"torch": torch.__version__, "transformers": transformers.__version__}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for case in cases:
            case_id = case.get("case_id") or case.get("question_id")
            if not case_id:
                raise ValueError("each input example must have a case_id or question_id")
            messages = input_messages(case)
            template_kwargs = {"tokenize": True, "add_generation_prompt": True, "return_dict": True, "return_tensors": "pt"}
            if args.disable_thinking:
                template_kwargs["enable_thinking"] = False
            batch = tokenizer.apply_chat_template(messages, **template_kwargs)
            batch = {key: value.to(device) for key, value in batch.items()}
            with torch.inference_mode():
                generated = model.generate(**batch, max_new_tokens=args.max_new_tokens, do_sample=False,
                                           pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_ids)
            output = tokenizer.decode(generated[0, batch["input_ids"].shape[-1]:], skip_special_tokens=True)
            stream.write(json.dumps({"case_id": case_id, "output": output, **common}, ensure_ascii=False) + "\n")
    print(json.dumps({"cases": len(cases), "output": str(args.output), **common}, ensure_ascii=False))


if __name__ == "__main__":
    main()
