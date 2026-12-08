# Umay 12B QLoRA pilot handoff — 2026-12-08

## Result

A short QLoRA adapter pilot completed on a Colab NVIDIA L4 (22.03 GiB reported VRAM). This is an experimental adapter on `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` at revision `a8e82a934394c6858f5ee545fa55e1e8cc67065f`; it is not a standalone Umay model or an Umay 1.0 release.

- Data source: `Uunan/turkish-knowledge-sft`, revision `ee6e20f207a9ef9cadc10b00072c6ef2a02f9817`; publisher claims Apache-2.0.
- Candidate data: 5,000 train / 1,000 evaluation rows. This pilot used only 400 / 100.
- Training: 25 optimizer steps, gradient accumulation 8, max sequence length 2,048.
- Same-source masked assistant-token cross entropy: 1.8924 before, 1.7101 after (2,437 evaluation tokens).
- Chat smoke: 12 fixed development cases, 8 passed all automated screens; 82.76% overall automated checks. Human review is still required.
- Peak allocated VRAM: 13.159 GiB; peak reserved: 13.408 GiB.

## Artifact

Colab session path: `/content/umay-12b-qlora/umay-12b-qlora-adapter.zip` (11,935,493 bytes; SHA-256 `c0c59f3254c3c4119e65d71807b20c6f6877adc4b9809cd794783ce6c48b1fe1`). Contains adapter weights, tokenizer/config, pilot report, dataset notice/audit, and chat smoke predictions/scores. The archive is currently only in ephemeral Colab session storage; it was not copied to Drive or this computer.

## Recovery status — 2026-12-08

The live Colab L4 session still contains the ZIP with the size and SHA-256 above; the runtime is active at the time of this check. A Drive copy has not been verified. Re-running `google.colab.files.download()` showed the expected size and hash in the notebook, but no local downloaded file was produced through the available browser download interface. Keep the runtime alive until a copy is independently verified. The notebook's displayed hash alone is not proof of a Drive backup.

## Limits and next step

The source is synthetic and its license is publisher-declared; neither legal status nor Turkish language quality received independent human review. The same-source loss and tiny smoke set do not establish general quality, real-document/accounting performance, 8-GiB feasibility, or 128k-context behavior. Retrieve the ZIP from Colab Files before disconnecting the runtime. The exact base model and its upstream license/notices are required to load the adapter.
