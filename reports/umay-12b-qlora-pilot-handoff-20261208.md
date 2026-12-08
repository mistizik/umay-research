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

## Recovery status — 2026-12-08, 12:58 Europe/Istanbul

The live Colab L4 session contains the later DocVQA archive `/content/umay-docvqa-12b-pilot-20261208/umay-12b-qlora-adapter.zip` (11,938,871 bytes; SHA-256 `af7b30615a4135a1ddfd2bc00e9fdd1ff108393f9ed887ccfbd1b616629e9008`). This is distinct from the earlier adapter at the path and hash in the Artifact section above. The notebook recheck confirms the later archive exists and its hash matches; `/content/drive/MyDrive` is absent. The UI shows one active session, 190.22 compute units remaining and 2.73 CU/hour; resource meters show 5.5/53.0 GB system RAM, 14.5/22.5 GB GPU RAM, and 8.2/235.7 GB disk. The approved target Drive folder still lists three older ZIPs and not this adapter. The Colab file-browser Download action and a temporary notebook `FileLink` did not produce a local file through the available browser download interface. The archive remains only in ephemeral Colab storage. Keep the runtime alive until it is copied and independently verified; the notebook's displayed hash alone is not proof of a Drive backup. Mounting Drive from the runtime would expand runtime access to the user's Drive and requires explicit confirmation at the time of that access change.

## Limits and next step

The source is synthetic and its license is publisher-declared; neither legal status nor Turkish language quality received independent human review. The same-source loss and tiny smoke set do not establish general quality, real-document/accounting performance, 8-GiB feasibility, or 128k-context behavior. Retrieve the ZIP from Colab Files before disconnecting the runtime. The exact base model and its upstream license/notices are required to load the adapter.

## Separate structured DocVQA run — 2026-12-08

A later, distinct run trained on the template-held-out split; it does not replace the earlier Uunan pilot above. It completed 375 optimizer steps over 3,000 rows on an NVIDIA L4, at max sequence length 2,048 and gradient accumulation 8. The pinned source is `Ethosoft/TR-DocVQA-Synth` revision `1f1ee4ba172c85a461fcbb62d41ddb04831f9736`; train/eval hashes are `5e94d8611a2f7ad484c77388b276a61fc8d99ad1185e409f4f929bcbbbbedde6` and `69d7ae1688d909d0cae9b4cf3249318534b993e81c59b88bb146ba3a12ad1bbf`. The prepared split had zero exact question/field-template overlap and zero document-ID overlap.

Mean training loss was `0.0162088263`. On a 128-example masked assistant-token evaluation (1,780 target tokens), cross entropy changed from `0.2216624652` to `0.0037311258`. The run took 7,839.6 seconds; peak allocated/reserved VRAM was 20.758/21.785 GiB. This very low same-source score can reflect memorization; it is not evidence of broad generalization or a human-reviewed quality gain.

The resulting experimental adapter archive is `/content/umay-docvqa-12b-pilot-20261208/umay-12b-qlora-adapter.zip`, 11,938,871 bytes, SHA-256 `af7b30615a4135a1ddfd2bc00e9fdd1ff108393f9ed887ccfbd1b616629e9008`. The Colab kernel confirms the file exists and the byte count, but attempts to transfer it through the browser download control did not produce a local file. No independent Drive backup is verified. Keep the Colab runtime alive until the archive is actually copied and its hash checked; do not mistake the older pilot's Drive copy for this artifact.

At 13:26 Europe/Istanbul, the Colab Files-pane Download action was retried with a browser download listener; no browser download event or local file appeared. The temporary notebook inspection cell was removed and Colab showed “All changes saved.” The L4 session remained active at 188.85 compute units and approximately 2.73 CU/hour. Drive mounting was not performed while its wider access scope awaits confirmation.

At 13:45 Europe/Istanbul, the Colab terminal rechecked the exact archive: `11,938,871` bytes, SHA-256 `af7b30615a4135a1ddfd2bc00e9fdd1ff108393f9ed887ccfbd1b616629e9008`. The UI showed one connected L4 session, 188.18 compute units, about 2.73 CU/hour, 5.3/53.0 GB system RAM, 14.5/22.5 GB GPU RAM, and 8.2/235.7 GB disk. A fresh read-only listing of the private Drive destination found only the three previously recorded ZIPs; the adapter was absent there and `/home/necoti/Downloads` had no local copy. The Colab Download menu action was tried again without yielding an accessible file.

At about 14:02 Europe/Istanbul, Drive access was approved for this backup attempt. Colab's DriveFS mount then failed after its 120-second timeout with `ValueError: mount failed`; the UI did not show a mounted Drive directory. The temporary copy cell was removed, and the Drive mount toggle is off. The archive remains only in ephemeral Colab storage. Keep this runtime alive until a local or Drive copy is made and its SHA-256 is independently verified.

The local research repository's full unittest discovery passed: 157 tests, 0 failures/errors (Python 3.14 environment supplied through Nix).

This is a LoRA adapter over the pinned 4-bit `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` base, not a from-scratch Umay 1.0 model or standalone weights. Its task is synthetic QA over structured invoice/contract/offer JSON; it does not test OCR, page layout, real documents, general chat, 128k context, or 8-GiB inference. The upstream model terms and dataset attribution notice still apply; this pilot is not release-ready.
