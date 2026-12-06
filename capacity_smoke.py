#!/usr/bin/env python3
"""Measure a bounded synthetic full-training step on an 8 GB CUDA device."""
import argparse, hashlib, json, time
from pathlib import Path
import torch
import transformers
from transformers import GPT2Config, GPT2LMHeadModel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seq-length', type=int, choices=(256, 512, 1024), required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('CUDA with BF16 support is required')
    torch.cuda.init()
    device = torch.device('cuda:0')
    free, total = torch.cuda.mem_get_info(device)
    if free < 6 * 1024**3: raise SystemExit('At least 6 GiB free VRAM required')
    # Cap this process to leave space for the display and other workloads.
    torch.cuda.set_per_process_memory_fraction(0.80, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(42)
    config = GPT2Config(vocab_size=8000, n_positions=1024, n_ctx=1024, n_embd=768,
                        n_layer=12, n_head=12, bos_token_id=None, eos_token_id=None)
    report = {'purpose': 'synthetic full-training capacity test; not model quality or Umay training',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'sequence_length': args.seq_length, 'batch_size': 1, 'steps': 3,
              'seed': 42, 'autocast': 'bfloat16', 'parameter_dtype': 'float32',
              'optimizer': 'AdamW', 'max_process_memory_fraction': 0.8,
              'gpu': torch.cuda.get_device_name(device), 'gpu_free_before_bytes': free, 'gpu_total_bytes': total,
              'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': transformers.__version__}
    with args.output.open('x', encoding='utf8') as f:
        try:
            model = GPT2LMHeadModel(config).to(device).train()
            report['parameters'] = sum(p.numel() for p in model.parameters())
            before = model.transformer.wte.weight[:16, :16].detach().clone()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
            inputs = torch.randint(0, config.vocab_size, (1, args.seq_length), device=device)
            losses = []
            torch.cuda.synchronize(device)
            started = time.perf_counter()
            for _ in range(3):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                    loss = model(input_ids=inputs, labels=inputs).loss
                if not torch.isfinite(loss).item(): raise RuntimeError('Non-finite loss')
                loss.backward()
                if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in model.parameters()):
                    raise RuntimeError('Non-finite gradient')
                optimizer.step()
                losses.append(float(loss.detach()))
            torch.cuda.synchronize(device)
            if torch.equal(before, model.transformer.wte.weight[:16, :16]): raise RuntimeError('No weight update')
            report.update(status='ok', elapsed_seconds=round(time.perf_counter()-started, 3),
                          losses=losses, weights_updated=True)
        except torch.cuda.OutOfMemoryError:
            report['status'] = 'out_of_memory'
        report['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        report['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report['status'] != 'ok': raise SystemExit(1)


if __name__ == '__main__': main()
