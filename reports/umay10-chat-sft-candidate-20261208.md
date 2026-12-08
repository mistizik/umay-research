# Umay 1.0 bilingual chat SFT candidate — 8 December 2026

An internal, ignored-data candidate was assembled from three pinned sources. The tracked [manifest](umay10-chat-sft-candidate-20261208.json) records source revisions, file SHA-256 values, filters, split counts, output hashes, prompts, and limits. No raw training text or model weights are in Git.

| Split | Rows | What it contains |
|---|---:|---|
| Train | 9,074 | 3,950 Turkish daily dialogues, 2,467 Turkish Chat Max examples, 2,657 English OASST1 first-turn pairs |
| Validation | 1,275 | 525 Turkish daily dialogues, 377 Turkish Chat Max examples, 373 English OASST1 first-turn pairs |
| Test | 1,171 | 525 Turkish daily dialogues, 326 Turkish Chat Max examples, 320 English OASST1 first-turn pairs |

The full candidate has 11,520 rows: 8,170 Turkish or Turkish-prompt examples and 3,350 English examples. All rows receive one consistent language-specific Umay system prompt. Chat Max is limited to Turkish-facing rows with no reasoning/tool flag; coding, tool use, math and other narrow classifier/extraction tasks are excluded. A bounded topic screen removed 53 rows and a contact/role/marker screen removed one more. OASST contributes only a reviewed, rank-0 English reply to each root prompt, after label and contact-pattern screens; it does not contribute full multi-turn trees. The original Daily Dialogues train/validation/test partitions are preserved. Chat Max topics and OASST tree IDs are SHA-256 grouped 80/10/10 to avoid group leakage.

## Status and limits

**Suitable for a short SFT smoke/pilot; not approved as final training data or a public dataset.** The two Turkish sources are synthetic and have not had human fluency/correctness review. OASST is older English-only data in this preparation. The derived holdouts are not blind external tests. Contact patterns and topic keywords are incomplete safety/privacy screens. Upstream license declarations (Apache-2.0 and CC BY 4.0) and required attribution are preserved in the manifest, but no legal review is claimed. The test split must not be used to tune prompts or training settings.

This candidate is not a pretraining corpus, a tested model, or evidence that the 4B/9B/12B variants fit the 8 GB GPU. The 4060 SSH preflight is still unreachable and no training was started.

## Reproduction

The Parquet reader is supplied by the temporary Nix environment; no project dependency was added:

```sh
cd outputs/anadolu-dil
python -m unittest -q test_prepare_umay10_chat_sft_candidate.py
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python313.withPackages (ps: [ ps.pyarrow ])' --command python prepare_umay10_chat_sft_candidate.py \
  --chatmax-dir ../../data/quarantine-turkish-chat-max-25k-7cf29049/source \
  --daily-dir data/quarantine-turkish-daily-dialogues-sft-20261208 \
  --daily-source-dir data/quarantine-turkish-daily-dialogues-5k-ed5f958a \
  --oasst-dir ../../data/quarantine-openassistant-oasst1-fdf72ae/source \
  --output ../../data/quarantine-umay10-chat-sft-candidate-20261208
```

The builder verifies pinned input hashes, normalizes role order, replaces source system prompts, screens basic contact patterns and reasoning markers, removes exact cross-split duplicates, and hashes each output. The builder's tests cover prompt replacement, basic exclusions, split determinism, and the OASST annotation threshold. This does not replace human review or model evaluation.
