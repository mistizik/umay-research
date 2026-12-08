# Akisame bilingual SFT source audit — 8 December 2026

Pinned `Neuratal/Akisame-v1.0-SFT` at `f4c0ebe5e145939b5ba7d21b36f9548bab98b272`; downloaded the 56,755,678-byte JSONL and card into the ignored workspace quarantine. SHA-256 values and aggregate structure counts are in [the machine report](akisame-sft-audit-f4c0ebe5.json). Raw examples are not copied into this repository.

## Observed structure

The file contains 15,499 valid JSON rows and no exact duplicate full conversations. The dataset card's six component counts sum to 12,495, not 15,499. The pinned file has 5,597 `agentic_react_cot` rows and 6,077 `turkish_gpt4_instruct` rows; the card says 5,593 and 3,077 respectively. This makes the published component/token percentages stale or incorrect. [The card](https://huggingface.co/datasets/Neuratal/Akisame-v1.0-SFT) also says 78% of tokens are `<think>` traces; the local scan confirms 5,917 rows contain a `<think>` marker and 5,821 contain tool activity.

The 1,500 `smoltalk_everyday` rows are structurally plain user/assistant conversations. Of 2,000 `huggingface_no_robots` rows, 1,840 are plain user/assistant conversations; 160 have system messages. All 5,597 agentic rows contain system, tool, and `<think>` content. The 6,077 Turkish instruction rows include 1,110 system messages and 219 tool-activity rows. These are aggregate shape checks, not semantic answer-quality or language identification.

## Rights and scope decision

**Do not use this composite as Umay 1.0 training data yet.** Its parent card declares Apache-2.0, but also discloses component licenses: No Robots is CC BY-NC 4.0, while the Turkish GPT-4 source and SmolTalk are asserted Apache-2.0. The No Robots component must be excluded for a commercially reusable model; the original [No Robots card](https://huggingface.co/datasets/HuggingFaceH4/no_robots) states its non-commercial license. The [parent card](https://huggingface.co/datasets/Neuratal/Akisame-v1.0-SFT) has an explicit non-commercial warning for that subset.

The Turkish component's linked [upstream repository](https://huggingface.co/datasets/iamkaankaraoglu/TR-GPT4-Instruct) returned HTTP 401 during this audit, so its contents, version, and rights could not be independently checked. The upstream [SmolTalk card](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) has no license metadata in its current API card data and exposes no repository `LICENSE` file; the parent card's Apache-2.0 assertion is not sufficient to resolve all upstream source terms. Do not infer the derivative dataset's license overrides the component sources.

Therefore the remaining apparently relevant portions are not cleared as a pair: Turkish provenance/rights are inaccessible, English SmolTalk component terms are not independently established, and No Robots is non-commercial. The repo stays limited to the aggregate audit; the ignored raw file remains quarantined and must not be published or used to train release weights.

The previous Turkish Daily Dialogues candidate remains 3,950 synthetic Turkish train, 525 validation, and 525 test rows; it is not bilingual and has no human naturalness review. **No Umay 1.0 bilingual chat dataset is ready, and this audit does not start training.**

## Reproduction

From this repository, after the pinned source is present in the ignored workspace quarantine:

```sh
python -m unittest -q test_audit_akisame_sft.py
python audit_akisame_sft.py \
  --data ../../data/quarantine-akisame-v1.0-sft-f4c0ebe5/source/akisame_train.jsonl \
  --card ../../data/quarantine-akisame-v1.0-sft-f4c0ebe5/source/README.md \
  --output /tmp/akisame-sft-audit.json
```

The Turkish-specific-character statistic is only a weak orthographic signal. The script does not determine language, semantic quality, personal-data clearance, copyright status, or training suitability.
