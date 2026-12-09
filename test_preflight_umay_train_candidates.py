import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from audit_umay_episode_groups import AuditError
from preflight_umay_train_candidates import check


def js(obj):
    return (json.dumps(obj, sort_keys=True) + "\n").encode()


def cohort(parent, tag, *, text=None, role="train", rubric=True, episode_id=None):
    loc = parent / tag
    loc.mkdir()
    row = {"episode_id": episode_id or tag+".e", "scenario_id": tag+".s", "group_id": tag+".g", "source_id": tag,
           "task_family": "edit", "split": role, "language": "tr", "messages": [
               {"role": "user", "content": text or tag+" sorusu"}, {"role": "assistant", "content": "cevap"}]}
    rr = {"episode_id": row["episode_id"], "rubric": "Correct field only.", "review_status": "pending"}
    files = {"train.jsonl": js(row), "candidate-rubrics.jsonl": js(rr) if rubric else b""}
    for n, b in files.items():
        (loc / n).write_bytes(b)
    manifest = {"schema":"mistizik/original-episode-seed-v1", "status":"pending_human_review_not_admitted",
                "human_quality_review":"pending", "quarantine":True, "permitted_role_if_reviewed":"train_only",
                "publication_approval":False, "private_user_records_used":False, "upstream_text_sources":[],
                "groups": 1, "source_id":tag, "authoring_cohort_id":tag+"a",
                "language_counts":{"tr":1},"task_families":{"edit":1},
                "source_sha256":hashlib.sha256(files["train.jsonl"]).hexdigest(),
                "files":{n:{"sha256":hashlib.sha256(b).hexdigest(),"bytes":len(b)} for n,b in files.items()}}
    raw = js(manifest)
    (loc / "authoring-receipt.json").write_bytes(raw)
    return loc,hashlib.sha256(raw).hexdigest()


class CandidatePreflightTests(unittest.TestCase):
    def test_counts_without_echoing_data_or_approving(self):
        with tempfile.TemporaryDirectory() as d:
            a,b=cohort(Path(d),"cohort.a"),cohort(Path(d),"cohort.b")
            report=check([a,b])
            self.assertEqual(report["status"],"review_ready_not_admitted")
            self.assertEqual((report["groups"],report["pending_rubrics"]),(2,2))
            self.assertNotIn(" sorusu",json.dumps(report))
            self.assertEqual(set(p.name for p in a[0].iterdir()), {"train.jsonl","candidate-rubrics.jsonl","authoring-receipt.json"})

    def test_compact_original_author_receipt_requires_explicit_no_external_sources(self):
        with tempfile.TemporaryDirectory() as d:
            loc, _ = cohort(Path(d), "cohort.b")
            path = loc/"authoring-receipt.json"
            m = json.loads(path.read_bytes())
            m["group_count"] = m.pop("groups")
            for k in ("source_sha256","task_families","publication_approval","private_user_records_used","upstream_text_sources"):
                m.pop(k)
            m.update(authorship="AI-authored", external_sources_used=False, private_records_used=False)
            def run():
                raw=js(m); path.write_bytes(raw)
                return check([(loc,hashlib.sha256(raw).hexdigest())])
            self.assertEqual(run()["groups"],1)
            m["external_sources_used"] = True
            with self.assertRaises(AuditError): run()

    def test_uppercase_authoring_ids_require_export_and_collisions_fail(self):
        with tempfile.TemporaryDirectory() as d:
            a=cohort(Path(d),"cohort.a",episode_id="B01")
            self.assertEqual(check([a])["rows_needing_canonical_id_export"],1)
            b=cohort(Path(d),"cohort.b",episode_id="b01")
            with self.assertRaises(AuditError): check([a,b])

    def test_norm_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            a=cohort(Path(d),"a",text="Aynı   soru")
            # Turkish dotted/dotless casing is not transliterated; use exact Unicode NFKC equivalence.
            c=cohort(Path(d),"c",text="Ａynı soru")
            with self.assertRaises(AuditError): check([a,c])

    def test_refuse_tampering_and_missing_rubric_and_other_split(self):
        with tempfile.TemporaryDirectory() as d:
            a=cohort(Path(d),"a")
            (a[0]/"train.jsonl").write_bytes(b"not the pinned bytes")
            for item in (a,cohort(Path(d),"b",rubric=False),cohort(Path(d),"c",role="validation")):
                with self.subTest(item=item[0].name), self.assertRaises(AuditError):
                    check([item])
