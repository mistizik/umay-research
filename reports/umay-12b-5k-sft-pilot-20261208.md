# Umay 12B, 5k-row SFT pilot — 8 December 2026

## Run state

The 5,000-row run completed in the user's Colab Pro L4 session. Do not treat earlier notebook output as this run's result: Colab retained outputs from earlier experiments after their temporary runtime files were deleted. This run starts from the uploaded and hash-verified Uunan pilot archive.

## Fixed inputs

- Base: `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit`, revision `a8e82a934394c6858f5ee545fa55e1e8cc67065f`.
- Data: `Uunan/turkish-knowledge-sft`, revision `ee6e20f207a9ef9cadc10b00072c6ef2a02f9817`; publisher claims Apache-2.0.
- Prepared split: 5,000 train / 1,000 evaluation rows; 4,981 / 1,000 distinct user groups. Train SHA-256 `71348ff325c3aee49658833a7a9602d7666ffb8dbc18ac9d05cf2db8bfbafb64`; evaluation SHA-256 `c6d808ad7c23e58b3316c584fbc8429b67aafe2a6e67244d2da230934f0a3ac1`.
- Independent local check found zero exact normalized user-prompt or user/assistant-pair overlap between the selected train and evaluation files. Training assistant-response length is median 1,307 characters, p95 2,955, max 6,689; truncation is governed by the 2,048-token cap.
- Data was prepared with exact normalized-pair deduplication and basic email, Turkish mobile-phone, and 11-digit ID-pattern quarantine. These automated filters do not establish factual correctness, naturalness, or privacy clearance.
- Runtime: Colab NVIDIA L4, 22.03 GiB VRAM; `torch 2.14.1+cu130`, `transformers 5.24.1`, `peft 0.22.0`, `bitsandbytes 0.50.2`.
- Training configuration: QLoRA, 4-bit frozen base, LoRA rank 4 on `q_proj`/`v_proj`, max sequence length 2,048, gradient accumulation 8, AdamW at `1e-4`; all 5,000 train and 1,000 evaluation rows are requested, with a 128-example masked-loss evaluation.
- Intended artifact path: `/content/umay-5k-sft-12b-20261208/umay-12b-qlora-adapter.zip`.

## Results

- 5,000 train rows and 1,000 evaluation rows tokenized; 625 optimizer steps; mean training loss `1.5252`; elapsed `7,812.2 s` (about 2 h 10 min).
- On 128 same-source held-out examples (58,693 assistant tokens), masked token cross-entropy went from `1.7772` before to `1.4628` after training. This is a training-source fit signal only.
- Peak allocated/reserved VRAM was `14.918/17.072 GiB` on the L4. The model is not shown to fit an 8-GiB card.
- Adapter archive in the live Colab runtime: 11,931,714 bytes, SHA-256 `075e8dc8fbd2d1a96ddc2d9b5dddd917f0918bf82f4c5ebfbaf219e8ddb4cabd`. The ZIP passed `zipfile.testzip()` in Colab. The archive has nine members and contains adapter weights/configuration, tokenizer assets, the run report, data audit, and source notice.
- Paired greedy smoke generation over the same 12 fixed prompts (`umay-chat-smoke-v0.1`, 64 new-token cap) scored 25/29 automated checks and 8/12 cases passing all screens for the base, versus 27/29 checks and 10/12 cases for the adapter. Cases SHA-256 `7478416a803e1f4bff430b4ddec0086feef0bff2e8bf516803cbfa135aaf6b91`; base predictions `755b49089bd3c3fa3f1012b3a37588eb7cd410301e77f4e5bc9102a18352a706`; adapter predictions `285a79c60448664b9f69744a41a532345d6e04836da5144e3c4fbbba1e015d55`. This is a tiny heuristic smoke test, not a Turkish benchmark or reliable quality claim.
- Manual spot-check of the generated adapter outputs found clear problems: the greeting is awkward Turkish; the contradiction case wrongly asserts that software cannot identify a difference between amounts; the VAT response repeats the VAT rate instead of giving three distinct inputs. The missing-invoice response correctly avoids inventing an IBAN. Thus the small heuristic-score increase does not establish that the adapter is better overall.
- The 11,931,714-byte adapter ZIP was copied to the user's private Drive folder `Umay SFT Pilot 2026-12-08` and downloaded to `/home/necoti/Downloads/umay-12b-qlora-adapter-5k-knowledge-pilot-20261208.zip`. Its SHA-256 matched `075e8dc8fbd2d1a96ddc2d9b5dddd917f0918bf82f4c5ebfbaf219e8ddb4cabd` in both locations; the local ZIP integrity check passed. Do not publish weights or the source dataset to GitHub.

## Interpretation limits

This is a narrow experimental adapter over an existing 12B model, not a from-scratch Umay 1.0 model. The source is synthetic and its license is publisher-declared. Same-source masked loss and a 12-prompt heuristic screen are not measures of general chat quality. This 2,048-token run does not demonstrate 128k-context training, Turkish document OCR/layout understanding, real accounting/legal performance, or fit on an 8-GiB GPU. Keep dataset contents and model weights out of the research Git repository. Human review and a broader held-out Turkish benchmark remain open.
