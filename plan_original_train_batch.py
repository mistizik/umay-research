#!/usr/bin/env python3
"""Plan 48 new original TRAIN briefs, not conversations, rubrics or admission.

Use a newly reserved batch ID for each authoring cohort. Reusing it recreates
the same plan; it does not allocate new groups. No corpus inputs are read.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys


PHASE = "TRAIN_DRAFT_ONLY_NOT_ADMITTED"
# Stable v1 matrix: keep order fixed to preserve group IDs and assignments.
DOMAINS = (
    "public_culture", "public_transport", "community_notices", "craft",
    "gardening", "food_service", "document_admin", "learning",
)
SKILLS = (
    "clarification", "grounded_synthesis", "constraint_transformation",
    "plain_explanation", "multi_step_planning", "update_repair",
)
# These are authoring boundaries, not prompts, expected answers or approval.
CONSTRAINTS = (
    "write_original_scenarios_in_the_requested_language",
    "use_fictional_details_and_only_self_contained_context",
    "no_personal_records_or_third_party_text",
    "no_regulated_medical_legal_or_financial_advice",
    "no_access_to_validation_or_locked_test_material",
    "human_review_required_before_admission",
)


def plan(batch_id):
    if not re.fullmatch(r"[a-z][a-z0-9-]{1,30}[a-z0-9]", batch_id):
        raise ValueError("Use a new 3–32 character lowercase batch ID.")
    rows = []
    for domain_index, domain in enumerate(DOMAINS):
        en_slot = (-2 * domain_index) % 3
        for slot in range(len(SKILLS)):
            skill = SKILLS[(slot + domain_index) % len(SKILLS)]
            language = "en" if slot % 3 == en_slot else "tr"
            # One EN and one TR multi-turn group per domain, not a language proxy.
            multi = slot in (en_slot + 3 * (domain_index % 2),
                             (en_slot + 1 + 3 * ((domain_index // 2) % 2)) % 6)
            group = f"umay-original-train-v1-{batch_id}-{len(rows) + 1:02d}"
            rows.append({
                "phase": PHASE, "split": "train",
                "group_id": group, "episode_id": f"{group}.e1", "scenario_id": f"{group}.s1",
                "domain_family": domain, "task_family": skill,
                "language": language, "interaction": "multi_turn" if multi else "single_turn",
                "user_turns": 2 if multi else 1, "constraints": CONSTRAINTS,
            })
    return rows


def encode(rows):
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows).encode()


def git_directory(path):
    marker = path / ".git"
    # A worktree marker can be a file; empty sandbox marker directories aren't checkouts.
    return (marker.is_symlink() or marker.is_file() or (marker / "HEAD").exists()
            or ((path / "HEAD").is_file() and (path / "objects").is_dir()))


def write_private(output, payload):
    parent = output.parent
    if (not output.is_absolute() or output.suffix != ".jsonl" or parent.resolve(strict=True) != parent):
        raise ValueError("Output needs a new absolute .jsonl path in a private, off-Git directory.")
    owner = parent.stat()
    if (owner.st_uid != os.getuid() or owner.st_mode & 0o077
            or any(git_directory(path) for path in (parent, *parent.parents))):
        raise ValueError("Output needs a new absolute .jsonl path in a private, off-Git directory.")
    # Exclusive creation also rejects existing links and files, including across runs.
    with os.fdopen(os.open(output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
        handle.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-id", required=True, help="a newly reserved authoring cohort ID")
    parser.add_argument("--output", type=Path, help="new absolute .jsonl outside Git in a user-only directory (default: stdout)")
    args = parser.parse_args()
    try:
        rows = plan(args.batch_id)
        payload = encode(rows)
        if args.output is None:
            sys.stdout.buffer.write(payload)
        else:
            write_private(args.output, payload)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")
    except OSError:
        parser.exit(2, "Could not create a new private output. No existing file was overwritten.\n")
    print(json.dumps({
        "phase": PHASE, "groups": len(rows), "language_counts": Counter(row["language"] for row in rows),
        "multi_turn_groups": sum(row["user_turns"] > 1 for row in rows),
        "plan_sha256": hashlib.sha256(payload).hexdigest(),
    }, sort_keys=True), file=sys.stderr)


if __name__ == "__main__":
    main()
