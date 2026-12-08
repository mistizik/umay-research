#!/usr/bin/env python3
"""Small, reproducible Qwen3 Turkish SFT pilot for a Colab T4."""

import argparse
import hashlib
import json
import random
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model
from pilot_artifacts import persist_archive, sha256_file


MODEL = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DATASET = "Uunan/turkish-knowledge-sft"
DATASET_REVISION = "ee6e20f207a9ef9cadc10b00072c6ef2a02f9817"


def read_jsonl(path, limit):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for _, line in zip(range(limit), f)]


def encode_rows(rows, tokenizer, max_length):
    encoded = []
    for row in rows:
        messages = row["messages"]
        # Mask the complete user turn. Qwen3's generation prompt adds a
        # no-thinking marker that is absent from stored assistant turns.
        prompt = tokenizer.apply_chat_template(
            messages[:1], tokenize=True, add_generation_prompt=False,
            enable_thinking=False,
        )
        full = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False,
            enable_thinking=False,
        )
        def token_ids(value):
            if hasattr(value, "ids"):
                value = value.ids
            elif hasattr(value, "input_ids"):
                value = value.input_ids
            elif isinstance(value, dict):
                value = value["input_ids"]
            if hasattr(value, "tolist"):
                value = value.tolist()
            if value and isinstance(value[0], list):
                value = value[0]
            return list(value)
        prompt, full = token_ids(prompt), token_ids(full)
        boundary = 0
        while boundary < min(len(prompt), len(full)) and prompt[boundary] == full[boundary]:
            boundary += 1
        # Qwen3 adds a template-only newline after the final message in a
        # standalone prompt; tolerate at most two suffix tokens, never a body mismatch.
        if boundary < len(prompt) - 2:
            raise ValueError(f"user-turn template diverges inside the prompt at token {boundary}/{len(prompt)}")
        if boundary >= max_length:
            continue
        ids = torch.tensor(full[:max_length], dtype=torch.long)
        labels = ids.clone()
        labels[:boundary] = -100
        if not (labels != -100).any():
            continue
        encoded.append((ids, labels))
    if not encoded:
        raise ValueError("no examples remain after tokenization/truncation")
    return encoded


def collate(batch, pad_id):
    ids, labels = zip(*batch)
    padded = pad_sequence(ids, batch_first=True, padding_value=pad_id)
    label_pad = pad_sequence(labels, batch_first=True, padding_value=-100)
    mask = torch.zeros_like(padded)
    for i, row in enumerate(ids):
        mask[i, :len(row)] = 1
    return {"input_ids": padded, "attention_mask": mask, "labels": label_pad}


@torch.no_grad()
def evaluate(model, data, pad_id, limit):
    model.eval()
    losses, tokens = [], 0
    loader = DataLoader(data[:limit], batch_size=1, collate_fn=lambda b: collate(b, pad_id))
    for batch in loader:
        batch = {k: v.to("cuda") for k, v in batch.items()}
        out = model(**batch)
        valid = int(batch["labels"].ne(-100).sum())
        losses.append(float(out.loss) * valid)
        tokens += valid
    model.train()
    return {"assistant_tokens": tokens, "masked_token_cross_entropy": sum(losses) / tokens}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path)
    ap.add_argument("--prepared-dir", type=Path,
                    help="Use an already prepared train.jsonl/eval.jsonl pair and pinned manifest")
    ap.add_argument("--prepare-script", default="prepare_turkish_sft.py")
    ap.add_argument("--work-dir", default="/content/umay-pilot")
    ap.add_argument("--persist-dir", type=Path,
                    help="Copy the finished adapter archive here after verifying its SHA-256; directory must already exist")
    ap.add_argument("--train-limit", type=int)
    ap.add_argument("--eval-limit", type=int)
    ap.add_argument("--max-length", type=int, default=768)
    ap.add_argument("--eval-examples", type=int, default=64)
    args = ap.parse_args()
    if args.train_limit is not None and args.train_limit < 1:
        ap.error("--train-limit must be positive")
    if args.eval_limit is not None and args.eval_limit < 1:
        ap.error("--eval-limit must be positive")
    if args.persist_dir is not None and not args.persist_dir.is_dir():
        ap.error("--persist-dir must be an existing directory (mount persistent storage first)")

    work = Path(args.work_dir)
    if args.source and args.prepared_dir:
        ap.error("choose --source or --prepared-dir, not both")
    prepared_manifest = None
    if args.prepared_dir:
        prepared = args.prepared_dir
        manifest_path = prepared / "manifest.json"
        if not manifest_path.is_file():
            ap.error("--prepared-dir must contain manifest.json, train.jsonl and eval.jsonl")
        prepared_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name in ("train.jsonl", "eval.jsonl"):
            path = prepared / name
            expected = prepared_manifest.get("outputs", {}).get(name, {}).get("sha256")
            if not path.is_file() or not expected or sha256_file(path) != expected:
                ap.error(f"prepared data missing or hash mismatch: {name}")
        provenance = {
            "dataset": prepared_manifest.get("dataset"),
            "revision": prepared_manifest.get("revision"),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "train_sha256": prepared_manifest["outputs"]["train.jsonl"]["sha256"],
            "eval_sha256": prepared_manifest["outputs"]["eval.jsonl"]["sha256"],
            "license_claim": prepared_manifest.get("dataset_license_claim"),
        }
        default_train_limit = prepared_manifest["outputs"]["train.jsonl"]["rows"]
        default_eval_limit = prepared_manifest["outputs"]["eval.jsonl"]["rows"]
    else:
        if not args.source:
            ap.error("provide either --source or --prepared-dir")
        prepared = work / "prepared"
        prepared.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            "python", args.prepare_script, str(args.source), str(prepared),
            "--train-limit", str(args.train_limit if args.train_limit is not None else 2000),
            "--eval-limit", str(args.eval_limit if args.eval_limit is not None else 1000),
            "--expected-sha256", "95e27dd45dfba11b91f467c901078054c5dc0dc95c38a6d64a7c99e4e48b5b3b",
        ], check=True)
        provenance = {
            "dataset": DATASET,
            "revision": DATASET_REVISION,
            "source_sha256": "95e27dd45dfba11b91f467c901078054c5dc0dc95c38a6d64a7c99e4e48b5b3b",
        }
        default_train_limit, default_eval_limit = 2000, 1000

    train_limit = args.train_limit if args.train_limit is not None else default_train_limit
    eval_limit = args.eval_limit if args.eval_limit is not None else default_eval_limit
    if train_limit < 1 or eval_limit < 1:
        ap.error("train/eval limits must be positive")

    random.seed(42)
    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = encode_rows(read_jsonl(prepared / "train.jsonl", train_limit), tokenizer, args.max_length)
    evaluation = encode_rows(read_jsonl(prepared / "eval.jsonl", eval_limit), tokenizer, args.max_length)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, device_map={"": 0}, attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        task_type="CAUSAL_LM",
    ))
    pad_id = tokenizer.pad_token_id
    baseline = evaluate(model, evaluation, pad_id, args.eval_examples)

    loader = DataLoader(train, batch_size=1, shuffle=True, generator=torch.Generator().manual_seed(42),
                        collate_fn=lambda b: collate(b, pad_id))
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01)
    model.train()
    steps = 0
    losses = []
    started = time.time()
    accum = 8
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        batch = {k: v.to("cuda") for k, v in batch.items()}
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at row {i}")
        (loss / accum).backward()
        losses.append(float(loss.detach()))
        if (i + 1) % accum == 0 or i + 1 == len(loader):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            if steps % 25 == 0:
                print(json.dumps({"step": steps, "rows": i + 1, "loss_recent": sum(losses[-25:]) / len(losses[-25:]),
                                  "elapsed_seconds": round(time.time() - started, 1)}), flush=True)

    final_eval = evaluate(model, evaluation, pad_id, args.eval_examples)
    output = work / "adapter"
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    if (prepared / "DATASET-NOTICE.txt").is_file():
        shutil.copyfile(prepared / "DATASET-NOTICE.txt", work / "DATASET-NOTICE.txt")
    if prepared_manifest is not None:
        shutil.copyfile(prepared / "manifest.json", work / "dataset-manifest.json")
    report = {
        "status": "pilot_sft_complete",
        "base_model": MODEL,
        "base_revision": MODEL_REVISION,
        "base_license": "Apache-2.0; upstream license and notices retained; this adapter does not replace it",
        "dataset": provenance["dataset"],
        "dataset_revision": provenance["revision"],
        "source_sha256": provenance.get("source_sha256"),
        "dataset_provenance": provenance,
        "train_rows_tokenized": len(train), "eval_rows_tokenized": len(evaluation),
        "max_length": args.max_length, "gradient_accumulation": accum,
        "optimizer_steps": steps, "train_loss_mean": sum(losses) / len(losses),
        "baseline_eval": baseline, "after_eval": final_eval,
        "elapsed_seconds": round(time.time() - started, 1),
        "limitations": ["Small LoRA adapter pilot, not Umay 1.0 or 12B.",
                        "Synthetic source; no human review or factual evaluation.",
                        "Same-source validation subset measures masked loss only, not conversational quality."],
    }
    report_path = work / "pilot-report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive_path = work / "umay-sft-adapter.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for file in sorted(output.rglob("*")):
            if file.is_file():
                archive.write(file, Path("adapter") / file.relative_to(output))
        archive.write(report_path, report_path.name)
        if (work / "DATASET-NOTICE.txt").is_file():
            archive.write(work / "DATASET-NOTICE.txt", "DATASET-NOTICE.txt")
        if (work / "dataset-manifest.json").is_file():
            archive.write(work / "dataset-manifest.json", "dataset-manifest.json")
    archive_sha256 = sha256_file(archive_path)
    print(json.dumps({"adapter_archive": str(archive_path), "bytes": archive_path.stat().st_size,
                      "sha256": archive_sha256}, ensure_ascii=False), flush=True)
    if args.persist_dir is not None:
        persisted_path, persisted_sha256 = persist_archive(archive_path, args.persist_dir)
        print(json.dumps({"persisted_archive": str(persisted_path), "sha256": persisted_sha256,
                          "verified": persisted_sha256 == archive_sha256}, ensure_ascii=False), flush=True)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
