# 12B QLoRA under an 8 GiB allocator cap — 8 December 2026

The pinned `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` checkpoint (`a8e82a934394c6858f5ee545fa55e1e8cc67065f`) loaded on a Colab L4 (22.03 GiB physical VRAM). PyTorch's per-process allocator was capped at 8.00 GiB. The existing training script used batch size 1, gradient accumulation 8, and a 256-token maximum sequence; limits were 16 training rows, 8 evaluation rows, and one optimizer step.

All 363 checkpoint shards loaded, but the run failed with CUDA OOM before completing the pilot. It requested another 2.50 GiB while the process used 7.93 GiB; PyTorch had allocated 7.74 GiB. No optimizer step or adapter artifact was produced by this capped run.

This is an allocator-cap simulation on a 22 GiB L4, not a physical 8 GiB card. It shows that the current all-on-GPU training path does not fit the 8 GiB cap even at 256 tokens. It does not rule out another implementation with CPU offload, a different base model, or a shorter sequence. It does make 12B QLoRA on the user's 8 GB RTX 4060 an unsupported target for this training script. The earlier 400-row pilot reached 13.159 GiB allocated VRAM; the distinct 3,000-row DocVQA pilot reached 20.758 GiB at 2,048 tokens. Both adapters remain experimental artifacts.

Both completed 12B pilot adapters are now backed up locally and in the user's private Drive; their hashes and links are in the [pilot handoff](umay-12b-qlora-pilot-handoff-20261208.md). The earlier 0.6B LoRA adapter artifacts were lost when their runtime ended. No standalone, locally downloadable, release-ready Umay model is currently available. The Colab runtime has been disconnected after both 12B archives were independently verified from Drive.
