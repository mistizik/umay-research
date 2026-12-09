import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import audit_umay_episode_groups as audit


def packed(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")


class EpisodeAuditTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.inventory = self.root / "inventory.json"
        self.paths = {role: self.root / f"{role}.jsonl" for role in audit.ROLES}
        self.rows = {
            role: [self.row(role, language) for language in ("tr", "en")] for role in audit.ROLES
        }
        self.sources = [self.source(role) for role in audit.ROLES]

    def source(self, role):
        return {
            "source_id": f"{role}-source", "revision": "frozen-v1",
            "source_sha256": audit.digest(f"source/{role}".encode()),
            "review_evidence_sha256": audit.digest(f"review/{role}".encode()),
            "provenance": ("independently_authored_original" if role == "locked_test"
                           else "first_party_original"),
            "status": audit.ADMITTED, "allowed_roles": [role],
            "authoring_cohort_id": f"{role}-team",
        }

    def row(self, role, language):
        return {
            "episode_id": f"{role}-{language}", "scenario_id": f"scenario-{role}",
            "group_id": f"group-{role}", "source_id": f"{role}-source",
            "language": language, "task_family": "audit-task", "split": role,
            "messages": [{"role": "user", "content": f"Fictional prompt {role} {language}."},
                         {"role": "assistant", "content": f"Fictional answer {role} {language}."}],
        }

    def write_fixture(self):
        pins = {}
        for role, path in self.paths.items():
            raw = b"".join(packed(row) + b"\n" for row in self.rows[role])
            pins[role] = audit.digest(raw)
            path.write_bytes(raw)
        self.lock = packed({"schema": audit.SCHEMA, "split_sha256": pins, "sources": self.sources})
        self.inventory.write_bytes(self.lock)
        return audit.digest(self.lock)

    def check(self):
        return audit.audit(self.inventory, self.write_fixture(), self.paths)

    def cli(self, pin):
        args = [sys.executable, "-B", str(Path(audit.__file__)), "--inventory", str(self.inventory),
                "--inventory-sha256", pin]
        for role, path in self.paths.items():
            args += ["--" + role.replace("_", "-"), str(path)]
        return subprocess.run(args, capture_output=True, text=True, check=False)

    def test_cli_pins_splits_and_prints_aggregate_only(self):
        self.rows["locked_test"][1]["translation_of"] = self.rows["locked_test"][0]["episode_id"]
        self.rows["train"][1]["messages"][0]["content"] = "Hello!"
        self.rows["validation"][1]["messages"][0]["content"] = "hello"
        result = self.cli(self.write_fixture())
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["status"], "split_audit_pass")
        self.assertEqual(payload["splits"]["locked_test"]["language"], {"tr": 1, "en": 1})
        self.assertEqual(payload["shared_trivial_greetings"], 1)
        self.assertNotIn("Fictional", result.stdout)
        self.assertNotIn("locked_test-source", result.stdout)
        self.assertNotIn("group-locked_test", result.stdout)

    def test_unapproved_inventory_does_not_leak_values_in_cli_output(self):
        self.sources[0]["status"] = "quarantined-sensitive-fixture-label"
        result = self.cli(self.write_fixture())
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("not reviewed", result.stderr)
        self.assertNotIn("sensitive-fixture-label", result.stderr)

    def test_unknown_and_role_mismatched_sources_are_rejected(self):
        for source in ("unknown-source", "locked_test-source"):
            with self.subTest(source=source):
                self.rows["train"][0]["source_id"] = source
                with self.assertRaisesRegex(audit.AuditError, "unknown or role-mismatched"):
                    self.check()

    def test_locked_source_cannot_share_roles_cohort_or_bytes(self):
        original = self.sources[2].copy()
        attempts = [
            ({"allowed_roles": ["train", "locked_test"]}, "not exclusively"),
            ({"authoring_cohort_id": self.sources[0]["authoring_cohort_id"]}, "cohorts"),
            ({"source_sha256": self.sources[0]["source_sha256"]}, "bytes are reused"),
            ({"provenance": "licensed_external"}, "not exclusively"),
        ]
        for edit, expected in attempts:
            with self.subTest(edit=edit):
                self.sources[2] = {**original, **edit}
                with self.assertRaisesRegex(audit.AuditError, expected):
                    self.check()

    def test_declared_translation_must_preserve_canonical_groups(self):
        trial = self.rows["locked_test"][1]
        trial["translation_of"] = self.rows["train"][0]["episode_id"]
        with self.assertRaisesRegex(audit.AuditError, "translation must point"):
            self.check()
        trial["translation_of"] = self.rows["locked_test"][0]["episode_id"]
        trial["group_id"] = "inconsistent-group"
        with self.assertRaisesRegex(audit.AuditError, "translation must point"):
            self.check()

    def test_source_scenarios_and_groups_cannot_cross_split(self):
        for marker in ("scenario_id", "group_id"):
            with self.subTest(marker=marker):
                chosen = self.rows["validation"][0]
                before = chosen[marker]
                chosen[marker] = self.rows["train"][0][marker]
                with self.assertRaisesRegex(audit.AuditError, "crosses splits"):
                    self.check()
                chosen[marker] = before

    def test_full_episode_exact_normalized_and_prompt_leaks(self):
        earlier = self.rows["train"][0]["messages"]
        later = self.rows["validation"][0]
        later["messages"] = earlier
        with self.assertRaisesRegex(audit.AuditError, "exact episode duplicate"):
            self.check()
        later["messages"] = [{**m, "content": m["content"].upper() + " "} for m in earlier]
        with self.assertRaisesRegex(audit.AuditError, "normalized episode duplicate"):
            self.check()
        later["messages"][1]["content"] = "Distinct fictional answer."
        with self.assertRaisesRegex(audit.AuditError, "normalized user prompt crosses splits"):
            self.check()

    def test_turkish_nfkc_detects_decomposed_text_without_transliteration(self):
        self.rows["train"][0]["messages"][0]["content"] = "Çekmece kodu 4?"
        self.rows["validation"][0]["messages"][0]["content"] = "  C\u0327EKMECE  KODU ４? "
        with self.assertRaisesRegex(audit.AuditError, "normalized user prompt crosses splits"):
            self.check()
        self.assertNotEqual(audit.canonical_prompt("İ"), audit.canonical_prompt("i"))
        self.assertNotEqual(audit.canonical_prompt("ı"), audit.canonical_prompt("i"))

    def test_locked_bytes_and_inventory_pin_fail_closed(self):
        pin = self.write_fixture()
        with self.assertRaisesRegex(audit.AuditError, "inventory bytes"):
            audit.audit(self.inventory, "0" * 64, self.paths)
        changed = self.rows["locked_test"][1]
        changed["messages"][1]["content"] = "New answer at same path."
        self.paths["locked_test"].write_bytes(b"".join(packed(row) + b"\n"
                                                       for row in self.rows["locked_test"]))
        result = self.cli(pin)
        self.assertEqual(result.returncode, 2)
        self.assertIn("split bytes", result.stderr)
        self.assertNotIn("New answer", result.stderr)

    def test_contact_pattern_flags_without_echoing_fixture(self):
        fabricated = "placeholder@example.invalid"
        self.rows["train"][0]["messages"][1]["content"] = fabricated
        result = self.cli(self.write_fixture())
        self.assertEqual(result.returncode, 2)
        self.assertIn("contact-pattern flag", result.stderr)
        self.assertNotIn(fabricated, result.stderr)

    def test_requires_bilingual_coverage_in_each_split(self):
        self.rows["validation"] = self.rows["validation"][:1]
        with self.assertRaisesRegex(audit.AuditError, "both Turkish and English"):
            self.check()


if __name__ == "__main__":
    unittest.main()
