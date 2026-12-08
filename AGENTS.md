# Repository guide

`umay-research` is the research record: data-source audits, tokenizer experiments, evaluation design, and decisions. Model serving/training code belongs in the separate `mistizik/umay` repository; selected tokenizer implementations will live separately once migrated.

## Keep context and reports focused

- Start with this file and the relevant section of `README.md`; read only the task-specific source or decision document needed for the current change.
- Do not scan or read the full `reports/` directory. Open a report only when the current task needs that exact run's evidence.
- Write or update a report only when it preserves a durable dataset provenance, benchmark result, training outcome, or decision needed to reproduce or review the work. Keep status updates in the conversation, not as new report files.
- Keep raw datasets, caches, model weights, and private artifacts out of Git.
- For GPU work, verify the live runtime before spending compute; a saved notebook output is not proof of a running session.
