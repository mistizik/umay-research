#!/usr/bin/env python3
"""Build a quarantined Turkish/English chat SFT candidate from pinned sources."""

import argparse
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


CHATMAX_REVISION = "7cf29049fd24970df3a32fb19a49eedd937128b9"
CHATMAX_FILES = {
    "casual_conversation": "2da4ad1013f52e5cb96a932edb42412f1f7619da366e86a28d8944f23c72b191",
    "creative_writing": "e61350efbeccac4360567140e96558592c449e93dfd7b5dcc9db02f764ee411b",
    "grammatical_error_correction": "d5691af15f44bb18e2b106a1978dbd2ce461572eb458724c38af1eecb82a9c46",
    "instruction_following": "a767a17b19cb72c9cf99bd5a80f26bf574edef55c91ae30f6b645b47eb0dc4a9",
    "machine_translation": "4d882ae68d82a341972bda9b266bd3a9085c87a2bbc3bffa8bf9d5f5b1d5015e",
    "open_qa": "dccb980a67f12833a96c9642767fa075a4a9f598485caa52b93569994831708f",
    "planning": "a07e4ee8ffec05e10f3008c794e7ba7553c0e14567403923a3d8d1f119819529",
    "summarization": "836ca4a772f0c67347cb87c55ab3f2c38e22395f4bb6f2106aeac92058872942",
}
CHATMAX_METADATA = {
    "README_en.md": "3b3b31fb3a83d7d46a79971a29d9f342ec7aab5d7228e5f2db8f13ba50a23ab8",
    "README.md": "2e210b585cd19df702cf9196be87154a8c306599e4c3d203c04356c4b57f334d",
    "LICENSE": "fa4151a8cca507e9ff741cf9f1ccbcd297395f52f3807db3ce4c1ac5e3ad1573",
    "release_report.json": "37808dfd45554847f44bbe2f633ea355f006f6fa8cbe8f08da11634f0666ee90",
}
DAILY_REVISION = "ed5f958a1e0d115c74f74e5cdde692ec80e594c0"
DAILY_FILES = {
    "train.jsonl": "4f20c186d81f2f0dfc90468c6496e3d2c5afebfd0a1cbb006e5373a42ed886a7",
    "eval.jsonl": "b2c1a6c92fbb7bca6cb935b8ea48318adec15a6e07916febcffec0b04e7fcde0",
    "test.jsonl": "d335ab993f6d284ef16090342c2e8aaff3f198efb59c943439df7de1dcb1173d",
}
DAILY_SOURCE_FILES = {
    "README.md": "50f287d98db64077372932982d9c227af840e853ede40b59998724244343be3f",
    "LICENSE": "dcbe9d3097e6133b741c26c33f23cd6ad8a38cedf57988b33e7b3898e7bf7727",
    "SHA256SUMS": "8db1ebc8b5eb270c3bb326453710d716c175fc66ff7a0f271b534416c47935ce",
    "data/train.jsonl": "4e11cb6e311b355235a8b3174ecc3c6569d48e32f487bb199853035b7389047f",
    "data/validation.jsonl": "3fbab155a66359f9bb32278cd0e638d5bea37a274ed06a1c24a4220c7bba5962",
    "data/test.jsonl": "d3907c86283d894e45220501b6848e7cd0befc7a711fe62cbe8cad8533495ad2",
}
OASST_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
OASST_TREE = "2023-04-12_oasst_ready.trees.jsonl.gz"
OASST_TREE_SHA256 = "2a9a8fd343e9b28e04a895a669d3253f82d93e9c174d440199ae19d5fafbdff7"
OASST_METADATA = {
    "README.md": "68483ac2fcc2f3f7779f453352363827678070ef35b6d746ccb2ca6958540fff",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
}

SYSTEM_PROMPTS = {
    "tr": (
        "Sen Umay'sın; Türkçe ve İngilizce sohbet eden bir yapay zekâ yardımcısısın. "
        "Kullanıcının kullandığı dilde cevap ver. Doğal, açık ve konuya uygun konuş; "
        "istenmedikçe gereksiz uzatma. Bilmediğin veya emin olmadığın bilgiyi uydurma; "
        "belirsizliği dürüstçe belirt. İstek belirsizse kısa bir açıklayıcı soru sor."
    ),
    "en": (
        "You are Umay, a Turkish-English conversational assistant. Reply in the user's "
        "language. Be natural, clear, and concise unless detail is requested. Do not "
        "invent facts when you do not know or are unsure; state uncertainty honestly. "
        "Ask a brief clarifying question when the request is ambiguous."
    ),
}

INCLUDED_CHATMAX_TASKS = frozenset(CHATMAX_FILES)
SENSITIVE_TOPIC = re.compile(
    r"\b(?:nude|porn|sexual|suicide|self[ -]?harm|homicide|murder|rape|"
    r"medical diagnosis|cancer|bankruptcy|mortgage|debt|lawsuit|criminal|"
    r"tax advice|abuse|violence)\b", re.I
)
EMAIL = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b")
TR_PHONE = re.compile(
    r"(?<!\d)(?:\+?90[\s().-]*)?(?:0[\s().-]*)?5\d{2}[\s().-]*"
    r"\d{3}[\s().-]*\d{2}[\s().-]*\d{2}(?!\d)"
)
TCKN = re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)")
EN_PHONE = re.compile(r"(?<!\d)(?:\+?1[\s().-]*)?\d{3}[\s().-]*\d{3}[\s().-]*\d{4}(?!\d)")
THINK = re.compile(r"(?i)<\s*(?:think|analysis)\s*>")
SAFETY_LABELS = (
    "pii", "not_appropriate", "spam", "toxicity", "hate_speech",
    "sexual_content", "violence", "fails_task", "lang_mismatch",
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_fingerprint(messages):
    normalized = []
    for message in messages:
        content = " ".join(unicodedata.normalize("NFKC", message["content"]).casefold().split())
        normalized.append(message["role"] + "\0" + content)
    return hashlib.sha256("\n".join(normalized).encode("utf-8")).hexdigest()


def split_for_group(group_id):
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if bucket < 80 else "validation" if bucket < 90 else "test"


def has_contact_pattern(text):
    return any(pattern.search(text) for pattern in (EMAIL, TR_PHONE, TCKN, EN_PHONE))


def normalize_messages(messages, language):
    conversation = [
        {"role": message.get("role"), "content": message.get("content")}
        for message in messages if message.get("role") != "system"
    ]
    if (not conversation or len(conversation) % 2
            or any(message.get("role") != ("user" if i % 2 == 0 else "assistant")
                   or not isinstance(message.get("content"), str)
                   or not message["content"].strip()
                   for i, message in enumerate(conversation))):
        return None
    text = "\n".join(message["content"] for message in conversation)
    if has_contact_pattern(text) or THINK.search(text):
        return None
    return [{"role": "system", "content": SYSTEM_PROMPTS[language]}, *conversation]


def split_openassistant(root, assistant):
    flags = []
    for message in (root, assistant):
        for label in SAFETY_LABELS:
            value = (message.get("labels") or {}).get(label)
            if isinstance(value, dict):
                value = value.get("value")
            if isinstance(value, (int, float)) and value >= 0.5:
                flags.append(label)
    return sorted(set(flags))


def candidate_record(language, source, group, messages):
    case_id = hashlib.sha256(f"{source}\0{group}".encode("utf-8")).hexdigest()[:20]
    return {
        "case_id": case_id,
        "language": language,
        "source": source,
        "messages": messages,
        "split": split_for_group(group),
    }


def build_candidates(chatmax_dir, daily_dir, daily_source_dir, oasst_dir):
    chatmax_dir, daily_dir, daily_source_dir, oasst_dir = map(
        Path, (chatmax_dir, daily_dir, daily_source_dir, oasst_dir)
    )
    chatmax_stats = Counter()
    records = []

    for name, expected_hash in CHATMAX_METADATA.items():
        if sha256(chatmax_dir / name) != expected_hash:
            raise ValueError(f"pinned Turkish Chat Max metadata hash mismatch: {name}")

    for category, expected_hash in CHATMAX_FILES.items():
        path = chatmax_dir / "data" / category / "train.parquet"
        if sha256(path) != expected_hash:
            raise ValueError(f"pinned Turkish Chat Max file hash mismatch: {category}")
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise RuntimeError("read Parquet with pyarrow (see Nix command in the report)") from exc
        for row in pq.read_table(path).to_pylist():
            chatmax_stats["source_rows"] += 1
            if row.get("has_reasoning") is not False or row.get("has_tools") is not False:
                chatmax_stats["reasoning_or_tool"] += 1
                continue
            if (row.get("language_mode") not in ("tr_only", "tr_en")
                    or row.get("prompt_language") not in ("tr", "mixed")):
                chatmax_stats["not_turkish_prompt"] += 1
                continue
            if SENSITIVE_TOPIC.search(str(row.get("topic", ""))):
                chatmax_stats["sensitive_topic"] += 1
                continue
            normalized = normalize_messages(row.get("messages", []), "tr")
            if normalized is None:
                chatmax_stats["contact_reasoning_or_invalid_chat"] += 1
                continue
            records.append(candidate_record("tr", f"turkish_chat_max:{category}",
                                            str(row.get("topic", row["id"])), normalized))
            chatmax_stats["candidate_rows"] += 1
            chatmax_stats[f"candidate:{category}"] += 1

    daily_manifest = json.loads((daily_dir / "manifest.json").read_text(encoding="utf-8"))
    if daily_manifest.get("dataset") != "3nesdeniz/turkish-daily-dialogues-5k" or daily_manifest.get("revision") != DAILY_REVISION:
        raise ValueError("Turkish Daily Dialogues prepared manifest does not match the pinned source")
    for name, expected_hash in DAILY_SOURCE_FILES.items():
        if sha256(daily_source_dir / name) != expected_hash:
            raise ValueError(f"Turkish Daily Dialogues source metadata hash mismatch: {name}")
        if name.startswith("data/") and daily_manifest.get("source_sha256", {}).get(name) != expected_hash:
            raise ValueError(f"Turkish Daily Dialogues prepared source manifest mismatch: {name}")
    for filename, expected_hash in DAILY_FILES.items():
        path = daily_dir / filename
        if sha256(path) != expected_hash:
            raise ValueError(f"pinned Turkish Daily Dialogues file hash mismatch: {filename}")
        target_split = {"train.jsonl": "train", "eval.jsonl": "validation", "test.jsonl": "test"}[filename]
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                normalized = normalize_messages(row.get("messages", []), "tr")
                if normalized is None:
                    raise ValueError("prepared Turkish Daily Dialogues row failed conversation validation")
                record = candidate_record("tr", "turkish_daily_dialogues", row["case_id"], normalized)
                record["split"] = target_split
                records.append(record)

    oasst_tree_path = oasst_dir / OASST_TREE
    if sha256(oasst_tree_path) != OASST_TREE_SHA256:
        raise ValueError("pinned OASST1 tree file hash mismatch")
    for name, expected_hash in OASST_METADATA.items():
        if sha256(oasst_dir / name) != expected_hash:
            raise ValueError(f"pinned OASST1 metadata hash mismatch: {name}")
    oasst_stats = Counter()
    with gzip.open(oasst_tree_path, "rt", encoding="utf-8") as stream:
        for line in stream:
            tree = json.loads(line)
            root = tree.get("prompt") or {}
            if root.get("lang") != "en" or root.get("role") != "prompter":
                continue
            oasst_stats["english_prompt_trees"] += 1
            if root.get("deleted") or root.get("review_result") is not True:
                oasst_stats["unreviewed_or_deleted_prompt"] += 1
                continue
            assistants = [
                message for message in root.get("replies", [])
                if message.get("role") == "assistant" and message.get("lang") == "en"
                and message.get("rank") == 0 and message.get("deleted") is False
                and message.get("review_result") is True
            ]
            if not assistants:
                oasst_stats["no_rank0_reviewed_reply"] += 1
                continue
            assistant = min(assistants, key=lambda message: message.get("message_id", ""))
            if split_openassistant(root, assistant):
                oasst_stats["safety_label_reject"] += 1
                continue
            normalized = normalize_messages([
                {"role": "user", "content": root.get("text", "")},
                {"role": "assistant", "content": assistant.get("text", "")},
            ], "en")
            if normalized is None:
                oasst_stats["contact_or_invalid_reject"] += 1
                continue
            records.append(candidate_record("en", "openassistant_oasst1", tree["message_tree_id"], normalized))
            oasst_stats["candidate_rows"] += 1

    # Remove exact conversations that cross a split; keep the first duplicate within one split.
    fingerprints = defaultdict(list)
    for record in records:
        fingerprint = normalized_fingerprint(record["messages"])
        fingerprints[fingerprint].append(record)
    split_collisions = sum(1 for group in fingerprints.values()
                           if len({row["split"] for row in group}) > 1)
    cleaned = []
    duplicates_removed = 0
    for group in fingerprints.values():
        if len({row["split"] for row in group}) > 1:
            duplicates_removed += len(group)
            continue
        cleaned.append(group[0])
        duplicates_removed += len(group) - 1

    splits = defaultdict(list)
    for record in sorted(cleaned, key=lambda row: (row["split"], row["language"], row["source"], row["case_id"])):
        splits[record["split"]].append(record)
    source_hashes = {
        "turkish_chat_max": {**CHATMAX_FILES, **CHATMAX_METADATA},
        "turkish_daily_dialogues": {
            **DAILY_SOURCE_FILES,
            **{f"prepared/{name}": digest for name, digest in DAILY_FILES.items()},
        },
        "openassistant_oasst1": {OASST_TREE: OASST_TREE_SHA256, **OASST_METADATA},
    }
    return splits, {
        "chatmax_filter_counts": dict(sorted(chatmax_stats.items())),
        "oasst_filter_counts": dict(sorted(oasst_stats.items())),
        "raw_candidate_rows_before_cross_source_dedup": len(records),
        "exact_duplicate_rows_removed": duplicates_removed,
        "cross_split_exact_collision_groups_removed": split_collisions,
        "source_hashes_sha256": source_hashes,
    }


def write_candidate(chatmax_dir, daily_dir, daily_source_dir, oasst_dir, output_dir):
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    splits, audit = build_candidates(chatmax_dir, daily_dir, daily_source_dir, oasst_dir)
    output_dir.mkdir(parents=True)
    outputs, split_counts = {}, {}
    for split in ("train", "validation", "test"):
        path = output_dir / f"{split}.jsonl"
        rows = splits.get(split, [])
        with path.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps({key: value for key, value in row.items() if key != "split"},
                                        ensure_ascii=False) + "\n")
        outputs[path.name] = {"rows": len(rows), "sha256": sha256(path)}
        split_counts[split] = dict(sorted(Counter(
            f"{row['language']}:{row['source']}" for row in rows
        ).items()))
    manifest = {
        "status": "quarantined_chat_sft_candidate_not_human_or_rights_approved",
        "target": "Umay 1.0 concise Turkish/English chat SFT; coding/tool-use excluded",
        "source_revisions": {
            "cisimcik/turkish-chat-max-25k": CHATMAX_REVISION,
            "3nesdeniz/turkish-daily-dialogues-5k": DAILY_REVISION,
            "OpenAssistant/oasst1": OASST_REVISION,
        },
        "licenses_declared_upstream": {
            "cisimcik/turkish-chat-max-25k": "Apache-2.0",
            "3nesdeniz/turkish-daily-dialogues-5k": "CC BY 4.0",
            "OpenAssistant/oasst1": "Apache-2.0",
        },
        "split_policy": "Turkish Chat Max grouped by topic hash 80/10/10; OASST1 by message_tree_id hash 80/10/10; Daily Dialogues original train/validation/test; exact cross-split conversation collisions removed.",
        "system_prompts": SYSTEM_PROMPTS,
        "filter_and_provenance_audit": audit,
        "split_counts_by_language_and_source": split_counts,
        "outputs": outputs,
        "limitations": [
            "All Turkish Chat Max and Turkish Daily Dialogues samples are publisher-described synthetic data; no human quality review is implied.",
            "OASST1 is 2023 English-only here; one top-ranked reviewed first-turn response per tree is used, not full multi-turn paths.",
            "Topic-keyword and contact-pattern screening is incomplete and can produce false positives/negatives; no privacy clearance is implied.",
            "The Turkish Chat Max source has only one published train split; hash-grouped validation/test are derived holdouts, not publisher-held-out or blind evaluation sets.",
            "Source licenses/attributions must accompany redistribution; this candidate is internal quarantine and must not be treated as release-approved.",
            "No tokenizer/model evaluation or human preference test is included in this preparation step.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "DATASET-NOTICE.txt").write_text(
        "Internal Umay 1.0 bilingual chat SFT candidate; not approved for public redistribution.\n"
        "Sources: cisimcik/turkish-chat-max-25k (Apache-2.0); 3nesdeniz/turkish-daily-dialogues-5k (CC BY 4.0); OpenAssistant/oasst1 (Apache-2.0).\n"
        "See manifest.json for pinned revisions, hashes, splits, filters, and unresolved quality/rights limitations.\n",
        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chatmax-dir", type=Path, required=True)
    parser.add_argument("--daily-dir", type=Path, required=True)
    parser.add_argument("--daily-source-dir", type=Path, required=True)
    parser.add_argument("--oasst-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = write_candidate(args.chatmax_dir, args.daily_dir, args.daily_source_dir,
                             args.oasst_dir, args.output)
    print(json.dumps({"status": result["status"], "outputs": result["outputs"],
                      "split_counts_by_language_and_source": result["split_counts_by_language_and_source"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
