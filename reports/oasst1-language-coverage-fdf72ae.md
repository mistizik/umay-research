# OpenAssistant OASST1 Turkish/English coverage audit — 8 December 2026

Pinned `OpenAssistant/oasst1` at `fdf72ae0827c1cda404aff25b6603abec9e3399b`. Downloaded only the ready message/tree gzip exports plus the repository card and license into ignored workspace quarantine. The two raw data hashes are verified by `audit_oasst1_language_coverage.py`; aggregate results are in [the machine report](oasst1-language-coverage-fdf72ae.json). Raw messages are not stored in this repository.

The ready messages file has 88,838 rows: 41,305 English and only 37 Turkish-tagged messages. Those 37 Turkish messages cover 9 message-tree IDs (10 prompter messages and 27 assistant messages); 36 have positive review metadata and one is negative. The paired tree export has 10,364 trees, only 9 of which have a Turkish prompt. English spans 3,765 message-tree IDs.

The Hub page labels OASST1 Apache-2.0 and lists Turkish among 35 languages, but the pinned ready export has too little Turkish material to be a useful bilingual Umay 1.0 chat dataset. It may be considered later as an English conversation source only after tree-path extraction, split mapping, quality review, and license notice handling. This audit did not form training examples or approve the dataset for Umay.

Reproduce from the workspace root with:

```sh
cd outputs/anadolu-dil
python -m unittest -q test_audit_oasst1_language_coverage.py
python audit_oasst1_language_coverage.py \
  --source-dir ../../data/quarantine-openassistant-oasst1-fdf72ae/source \
  --output /tmp/oasst1-language-coverage.json
```

The language counts come from the source `lang` field. They do not validate content fluency, correctness, privacy, or suitability for training.
