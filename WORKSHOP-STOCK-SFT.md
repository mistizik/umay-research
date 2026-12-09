# Workshop stock-card SFT candidate v2

This is a small, AI-assisted, project-authored synthetic candidate. No private conversations, commercial documents, customer records, downloaded corpora or benchmark examples are inputs. All codes, locations and quantities are generated. It targets three narrow behaviours: read a requested field, subtract a stated quantity, and state when a field is absent. It is not general language training, accounting or a conversation-quality benchmark.

From the research repository, choose a **new private directory outside Git**:

```sh
python -B -m unittest -q test_prepare_workshop_stock_candidate.py
python -B prepare_workshop_stock_candidate.py --output ../../data/quarantine-workshop-stock-candidate-v2
```

Version 2 corrects English singular/plural in all four subtraction prompts and deterministically includes one-unit cases in both splits. Version 1 remains quarantined and must not be approved; its files are not overwritten.

The generator uses fixed templates and SHA-256-derived integers. All three questions about one card stay in the same split, both languages included. Train has 80 fictional scenarios / 240 rows (160 TR, 80 EN); validation has 16 other scenarios / 48 rows (32 TR, 16 EN). Each task has equal representation; validation uses different layout, identifier namespace, question templates, and cards. Shared task definitions and repeated short answers are intentional. Validation is not blind, production-like, or evidence of generalization. No final test set is generated here. Never train on private held-out evaluations.

Only generator/tests/docs belong in Git. Outputs stay private: `train.jsonl`, `validation.jsonl`, and `human_review.jsonl` (12 sampled rows already present in the respective splits; never append the queue to training). `manifest.json` identifies exact artifact and generator hashes. The canonical schema, wording, or generator-source digest changing requires a new review; do not edit a pending manifest to manufacture approval. The training entry point does not accept this candidate.

**Human review queue**: sample one case per split, language, and task. For each case check that the request reads naturally, the card contains all information needed (or intentionally omits the requested field), the exact answer is correct with no unstated assumptions, and no identity or source comes from real people or records. Mark pass / revise / exclude in a separate private review record referencing the manifest SHA-256 and case IDs. Independently check project authorship, rights and intended private use before considering any data approval. The 12-case screen does not certify the other rows; inspect all templates/edge cases and distribution before use. If any issue is found, revise the generator, regenerate under a new path, and re-review. Automated checks of every exact answer do not establish human fluency or rights.

Even if reviewed later, treat a first adapter as a narrow SFT experiment: freeze a separate evaluation, measure the unmodified base and adapter under identical actual hardware, revision, tokenization, generation and scoring; assess general TR/EN quality separately. The heterogeneous earlier 11,520-row corpus stays quarantined.
