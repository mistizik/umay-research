#!/usr/bin/env python3
"""Offline audit for a small, pre-split bilingual episode corpus.

Pin the independent custodian's admission inventory SHA-256 when invoking.
The inventory declares approvals; this tool never performs human or rights
review, authors a test, assigns splits, writes records or prints source text.
Use only inside the trusted data-review environment, not in the training job.
Fingerprint sets are in-memory; this tool is for pilot-sized collections.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string
import unicodedata

from prepare_umay10_chat_sft_candidate import has_contact_pattern, normalized_fingerprint


SCHEMA = "mistizik/umay-episode-source-inventory-v1"
ROLES = ("train", "validation", "locked_test")
LANGUAGES = {"tr", "en"}
PROVENANCE = {"first_party_original", "licensed_external", "independently_authored_original"}
ADMITTED = "approved_for_listed_roles"
ROW_KEYS = {"episode_id", "scenario_id", "group_id", "source_id", "language", "task_family", "split", "messages"}
SOURCE_KEYS = {"source_id", "revision", "source_sha256", "provenance", "allowed_roles", "status",
               "review_evidence_sha256", "authoring_cohort_id"}
MAX_METADATA_BYTES = 512 * 1024
MAX_ROW_BYTES = 256 * 1024
OPAQUE_ID = re.compile(r"[a-z0-9][a-z0-9._:-]{0,127}\Z")
SHA256 = re.compile(r"[0-9a-f]{64}\Z")
GREETING = {"hi", "hello", "hey", "good morning", "good evening", "merhaba", "selam", "günaydın", "iyi akşamlar"}


class AuditError(ValueError):
    """Rejection with a fixed reason; never copy rows or keys into errors."""


def unique_json(raw):
    def object_from_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise AuditError("duplicate JSON key")
            result[key] = value
        return result
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=object_from_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise AuditError("invalid UTF-8 JSON input") from None


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def valid_id(value):
    return isinstance(value, str) and OPAQUE_ID.fullmatch(value) is not None


def valid_sha(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def present_id(mapping, key):
    if not valid_id(mapping.get(key)):
        raise AuditError("invalid or missing opaque identifier")
    return mapping[key]


def inventory_from_file(path, expected):
    if not valid_sha(expected) or not path.is_file():
        raise AuditError("missing inventory or invalid expected inventory SHA-256")
    with path.open("rb") as file:
        raw = file.read(MAX_METADATA_BYTES + 1)
    if len(raw) > MAX_METADATA_BYTES or digest(raw) != expected:
        raise AuditError("inventory bytes do not match the pinned SHA-256")
    value = unique_json(raw)
    if (not isinstance(value, dict) or set(value) != {"schema", "split_sha256", "sources"}
            or value["schema"] != SCHEMA or not isinstance(value["sources"], list) or not value["sources"]):
        raise AuditError("invalid source inventory schema")
    fingerprints = value["split_sha256"]
    if (not isinstance(fingerprints, dict) or set(fingerprints) != set(ROLES)
            or not all(valid_sha(item) for item in fingerprints.values())
            or len(set(fingerprints.values())) != len(ROLES)):
        raise AuditError("each split requires its own pinned SHA-256")
    sources = {}
    cohorts = {role: set() for role in ROLES}
    for item in value["sources"]:
        if not isinstance(item, dict) or set(item) != SOURCE_KEYS:
            raise AuditError("invalid source record")
        source = present_id(item, "source_id")
        cohort = present_id(item, "authoring_cohort_id")
        revision = present_id(item, "revision")
        declared = item["allowed_roles"]
        authoring = item["provenance"]
        approved = item["status"]
        if (
            source in sources or revision in {"main", "master", "head", "latest", "dev"}
            or not valid_sha(item["source_sha256"]) or not valid_sha(item["review_evidence_sha256"])
            or item["source_sha256"] == item["review_evidence_sha256"]
            or not isinstance(authoring, str) or authoring not in PROVENANCE
            or approved != ADMITTED
            or not isinstance(declared, list) or not declared
            or any(not isinstance(role, str) or role not in ROLES for role in declared)
            or len(set(declared)) != len(declared)
        ):
            raise AuditError("source is unknown, unpinned or not reviewed for listed roles")
        if "locked_test" in declared and (declared != ["locked_test"] or authoring != "independently_authored_original"):
            raise AuditError("locked-test source is not exclusively independently authored for that role")
        for role in declared:
            cohorts[role].add(cohort)
        sources[source] = item
    if not cohorts["locked_test"] or cohorts["locked_test"] & (cohorts["train"] | cohorts["validation"]):
        raise AuditError("locked-test authoring cohorts are missing or reused")
    locked_hashes = {source["source_sha256"] for source in sources.values()
                     if source["allowed_roles"] == ["locked_test"]}
    development_hashes = {source["source_sha256"] for source in sources.values()
                          if source["allowed_roles"] != ["locked_test"]}
    if locked_hashes & development_hashes:
        raise AuditError("locked-test source bytes are reused under another source ID")
    return fingerprints, sources


def validated_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise AuditError("invalid conversation shape")
    offset = 0
    for i, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise AuditError("invalid message schema")
        role, content = message["role"], message["content"]
        if i == 0 and role == "system":
            offset = 1
        elif role != ("user" if (i - offset) % 2 == 0 else "assistant"):
            raise AuditError("invalid conversation role order")
        if not isinstance(content, str) or not content.strip() or has_contact_pattern(content):
            raise AuditError("empty message or contact-pattern flag")
    if (len(messages) - offset) < 2 or (len(messages) - offset) % 2:
        raise AuditError("conversation must contain complete user/assistant turns")
    return messages


def canonical_prompt(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def assign_once(index, key, split, reason):
    if index.setdefault(key, split) != split:
        raise AuditError(reason)


def audit(path_inventory, inventory_sha, paths):
    expected, sources = inventory_from_file(path_inventory, inventory_sha)
    if set(paths) != set(ROLES):
        raise AuditError("missing required split")
    episodes, translations, scenarios, groups = {}, {}, {}, {}
    exact, normalized, user_prompts, greetings = set(), set(), {}, {}
    counts = {}
    for split in ROLES:
        path = paths[split]
        if not path.is_file():
            raise AuditError("missing split file")
        source_ids, cohort_ids = set(), set()
        langs, tasks, origin = Counter(), Counter(), Counter()
        h = hashlib.sha256()
        with path.open("rb") as file:
            while raw := file.readline(MAX_ROW_BYTES + 1):
                if len(raw) > MAX_ROW_BYTES:
                    raise AuditError("episode exceeds audit row size")
                h.update(raw)
                row = unique_json(raw)
                if (not isinstance(row, dict) or not ROW_KEYS <= row.keys()
                        or row.keys() - ROW_KEYS - {"translation_of", "authoring_cohort_id"}
                        or row["split"] != split):
                    raise AuditError("invalid episode schema or mismatched split")
                episode = present_id(row, "episode_id")
                scenario = present_id(row, "scenario_id")
                group = present_id(row, "group_id")
                source_id = present_id(row, "source_id")
                task = present_id(row, "task_family")
                lang = row["language"]
                source = sources.get(source_id)
                if source is None or split not in source["allowed_roles"]:
                    raise AuditError("unknown or role-mismatched episode source")
                cohort = source["authoring_cohort_id"]
                if "authoring_cohort_id" in row and row["authoring_cohort_id"] != cohort:
                    raise AuditError("episode contradicts admitted authoring cohort")
                if not isinstance(lang, str) or lang not in LANGUAGES or episode in episodes:
                    raise AuditError("invalid language or duplicate episode ID")
                translated = row.get("translation_of")
                if translated is not None:
                    if not valid_id(translated) or episode == translated:
                        raise AuditError("invalid declared translation origin")
                    translations[episode] = translated
                episodes[episode] = (split, scenario, group, lang)
                assign_once(scenarios, scenario, split, "scenario crosses splits")
                assign_once(groups, group, split, "episode group crosses splits")
                messages = validated_messages(row["messages"])
                exact_key = digest(json.dumps(messages, ensure_ascii=False, sort_keys=True,
                                              separators=(",", ":")).encode("utf-8"))
                norm_key = normalized_fingerprint(messages)
                if exact_key in exact:
                    raise AuditError("exact episode duplicate")
                if norm_key in normalized:
                    raise AuditError("normalized episode duplicate")
                exact.add(exact_key)
                normalized.add(norm_key)
                for message in messages:
                    if message["role"] != "user":
                        continue
                    prompt = canonical_prompt(message["content"])
                    greeting = prompt.strip(string.punctuation + " ¡¿")
                    if greeting in GREETING:
                        greetings.setdefault(greeting, set()).add(split)
                    else:
                        assign_once(user_prompts, digest(prompt.encode("utf-8")), split,
                                    "normalized user prompt crosses splits")
                source_ids.add(source_id)
                cohort_ids.add(cohort)
                langs[lang] += 1
                tasks[task] += 1
                origin[source["provenance"]] += 1
        if h.hexdigest() != expected[split]:
            raise AuditError("split bytes do not match the pinned SHA-256")
        if set(langs) != LANGUAGES:
            raise AuditError("each split must include both Turkish and English")
        counts[split] = {"rows": sum(langs.values()), "language": dict(langs), "task_families": dict(tasks),
                         "provenance": dict(origin), "sources": len(source_ids), "authoring_cohorts": len(cohort_ids)}
    for episode, origin in translations.items():
        target = episodes.get(origin)
        current = episodes[episode]
        if target is None or target[:3] != current[:3] or target[3] == current[3] or origin in translations:
            raise AuditError("translation must point directly to a root episode in the same scenario, group and split")
    return {"status": "split_audit_pass", "inventory_sha256": inventory_sha, "split_sha256": expected,
            "splits": counts, "shared_trivial_greetings": sum(len(roles) > 1 for roles in greetings.values()),
            "limits": ["declarations require independent human and rights review",
                       "this audit does not establish absence of semantic overlap or private data",
                       "Unicode NFKC/casefold is not Turkish-locale casing or transliteration",
                       "locked-test records must remain out of training and model selection"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    for role in ROLES:
        parser.add_argument("--" + role.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = audit(args.inventory, args.inventory_sha256, {role: getattr(args, role) for role in ROLES})
    except AuditError as exc:
        parser.exit(2, f"episode admission rejected: {exc}\n")
    except (OSError, UnicodeError):
        parser.exit(2, "episode admission rejected: unreadable or invalid local input\n")
    print(json.dumps(result, ensure_ascii=True, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
