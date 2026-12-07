# Fatrocu synthetic invoice dev set v0.1

This is a deterministic, fully synthetic **development fixture**, not a final benchmark or evidence of model quality. It contains 24 Turkish invoice-like text documents: 18 with explicit totals and 6 that require human review because the total is missing or conflicting. It contains no real customer or vendor records. Do not add benchmark records to training data.

Generate a fresh copy without overwriting an existing file:

```sh
python fatrocu_eval.py generate --output benchmarks/fatrocu/dev-v0.1.jsonl
```

For each `case_id`, ask the model to return one JSON object with `status` (`complete` or `review`), `invoice_number`, ISO `date`, `supplier`, numeric `subtotal`, `vat`, and `total` in TRY, plus `evidence_quote` copied verbatim from the source document. Store one prediction per JSONL row as `{"case_id":"...","output":"<JSON string>"}`. Then score it:

```sh
python fatrocu_eval.py score --dataset benchmarks/fatrocu/dev-v0.1.jsonl --predictions predictions.jsonl --output reports/fatrocu-dev-v0.1-scores.json
```

The scorer reports JSON parse rate, status accuracy, recall on review-required cases, unnecessary-review rate on complete cases, exact text-field accuracy, numeric accuracy within 0.01 TRY, duplicate/extra/missing prediction IDs, and whether the quote occurs verbatim in the document. Quote matching checks only that the text exists; it does **not** establish that the quote supports the answer. This fixture does not test OCR, PDFs, long context, Turkish legal/tax compliance, withholding, multiple tax rates on one invoice, accounting reconciliation, or real-world error rates. Human semantic review and a separate, access-controlled final test set remain necessary.
