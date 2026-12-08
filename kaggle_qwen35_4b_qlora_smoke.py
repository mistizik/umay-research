#!/usr/bin/env python3
"""Reproduce the short synthetic Qwen3.5-4B QLoRA allocator-cap probe."""

import argparse
import gc
import json
import time

import bitsandbytes
import peft
import torch
import torch.nn.functional as F
import transformers
from torch.utils.checkpoint import checkpoint
from torch import nn
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


MODEL = "Qwen/Qwen3.5-4B-Base"
REVISION = "1001bb4d826a52d1f399e183466143f4da7b741b"
TEXT = "Türkiye’de kamu belgelerinde tarih, ekler ve tutarlar birbiriyle tutarlı olmalıdır. "


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--allocator-cap-gib", type=float, default=7.75)
    parser.add_argument("--loss-chunk-tokens", type=int, default=0,
                        help="checkpoint vocabulary-logit loss in chunks; 0 uses the model's full-logit loss")
    args = parser.parse_args()
    if args.sequence_length < 1 or args.allocator_cap_gib <= 0 or args.loss_chunk_tokens < 0:
        parser.error("sequence length and allocator cap must be positive; loss chunk cannot be negative")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    torch.manual_seed(42)
    free, total = torch.cuda.mem_get_info(0)
    cap_fraction = args.allocator_cap_gib / (total / 2**30)
    if cap_fraction > 1:
        parser.error("allocator cap cannot exceed physical GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap_fraction, 0)
    torch.cuda.reset_peak_memory_stats(0)
    started = time.time()
    stage = "tokenizer"
    result = {
        "model": MODEL,
        "revision": REVISION,
        "sequence_length_requested": args.sequence_length,
        "allocator_cap_gib": round(total * cap_fraction / 2**30, 3),
        "gpu": torch.cuda.get_device_name(0),
        "physical_gpu_gib": round(total / 2**30, 3),
        "free_before_gib": round(free / 2**30, 3),
        "runtime": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
            "bitsandbytes": bitsandbytes.__version__,
        },
    }
    names = ("loss", "optimizer", "batch", "encoded", "model", "tokenizer", "core", "hidden", "labels", "losses", "ids")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        quantization = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        stage = "4-bit model load"
        model = Qwen3_5ForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            quantization_config=quantization,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            low_cpu_mem_usage=True,
            attn_implementation="sdpa",
        )
        model.config.use_cache = False
        stage = "QLoRA setup and tokenization"
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        linear_names = {
            name.rsplit(".", 1)[-1]
            for name, module in model.named_modules()
            if isinstance(module, nn.Linear)
        }
        targets = [name for name in ("q_proj", "v_proj", "in_proj_qkv", "out_proj") if name in linear_names]
        if not targets:
            raise RuntimeError("no expected attention projection modules found")
        model = get_peft_model(model, LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        ))
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        trainable_count = sum(parameter.numel() for parameter in trainable)
        device = next(model.parameters()).device
        if args.loss_chunk_tokens:
            core = model.get_base_model()
            encoded = tokenizer(
                TEXT * max(16, args.sequence_length // 4),
                return_tensors="pt",
                truncation=True,
                max_length=args.sequence_length,
                padding=False,
            )
            ids = encoded["input_ids"].to(device)
            if ids.shape[1] != args.sequence_length:
                raise AssertionError(f"expected {args.sequence_length} tokens, got {ids.shape[1]}")
            labels = ids[:, 1:]
        else:
            encoded = tokenizer(
                TEXT * 16,
                return_tensors="pt",
                truncation=True,
                max_length=args.sequence_length,
                padding="max_length",
            )
            batch = {key: value.to(device) for key, value in encoded.items()}
            batch["labels"] = batch["input_ids"].clone()
        optimizer = torch.optim.AdamW(trainable, lr=1e-4)
        before = [parameter.detach().clone() for parameter in trainable]

        stage = "forward loss"
        optimizer.zero_grad(set_to_none=True)
        if args.loss_chunk_tokens:
            model.train()
            hidden = core.model(input_ids=ids, use_cache=False).last_hidden_state[:, :-1, :]
            losses = []
            for start in range(0, labels.shape[1], args.loss_chunk_tokens):
                hidden_chunk = hidden[:, start:start + args.loss_chunk_tokens, :]
                label_chunk = labels[:, start:start + args.loss_chunk_tokens]

                def chunk_loss(hidden_states, targets):
                    logits = core.lm_head(hidden_states).float()
                    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")

                losses.append(checkpoint(chunk_loss, hidden_chunk, label_chunk, use_reentrant=False))
            loss = torch.stack(losses).sum() / labels.numel()
        else:
            loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError("training loss is not finite")
        stage = "backward"
        loss.backward()
        if not all(parameter.grad is None or torch.isfinite(parameter.grad).all() for parameter in trainable):
            raise FloatingPointError("a trainable gradient is not finite")
        stage = "optimizer step"
        optimizer.step()
        torch.cuda.synchronize()
        changed = any(not torch.equal(old, new.detach()) for old, new in zip(before, trainable))
        if not changed:
            raise AssertionError("optimizer step did not change any trainable parameter")
        result.update({
            "status": "pass",
            "sequence_length_observed": int(ids.shape[1] if args.loss_chunk_tokens else batch["input_ids"].shape[1]),
            "loss_chunk_tokens": args.loss_chunk_tokens or None,
            "lora_targets": targets,
            "trainable_parameters": trainable_count,
            "loss": float(loss.detach()),
            "trainable_parameter_changed": changed,
        })
    except Exception as error:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        result.update({"status": "fail", "failure_stage": stage,
                       "error_type": type(error).__name__, "error": str(error)[:1000]})
    finally:
        result["elapsed_seconds"] = round(time.time() - started, 2)
        result["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(0) / 2**30, 3)
        result["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(0) / 2**30, 3)
        for name in names:
            globals().pop(name, None)
        gc.collect()
        torch.cuda.empty_cache()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
