#!/usr/bin/env python3
"""Create a small private, first-party synthetic SFT candidate; never approves it."""
import argparse
import hashlib
import json
import os
import subprocess
from collections import Counter
from pathlib import Path

SCHEMA = "mistizik/workshop-stock-candidate-v2"
STATUS = "unreviewed_synthetic_candidate_not_approved_for_training"
FAMILIES = ("lookup", "remaining", "absent")
SIZES = {"train": 80, "validation": 16}
LANGS = ("tr", "en")
# Each split uses its own card layout, scenario namespace and question wording.
CARDS = {
    ("train", "tr"): "Atölye stok kartı\nParça kodu: {code}\nRaf: {shelf}\nEldeki adet: {stock}",
    ("train", "en"): "Workshop stock card\nPart code: {code}\nShelf: {shelf}\nQuantity on hand: {stock}",
    ("validation", "tr"): "Sayım fişi | Kalem: {code} | Konum: {shelf} | Mevcut: {stock} adet",
    ("validation", "en"): "Stocktake slip | Item: {code} | Location: {shelf} | Available: {stock} units",
}
QUESTIONS = {
    ("train", "tr"): (
        ("Parça kodunu aynen yaz.", "Yalnızca raf etiketini yaz."),
        ("{used} parça kullanılırsa kaç adet kalır? Yalnızca sayıyı yaz.",
         "Bu stoktan {used} adet çıkar. Geriye kalan adedi rakamla belirt."),
        ("Kartta {field} bilgisi nedir? Yazmıyorsa yalnızca “Belirtilmemiş.” de.",
         "{field_cap} bilgisini bildir. Kayıtta yoksa “Belirtilmemiş.” diye yanıtla."),
    ),
    ("train", "en"): (
        ("Copy only the part code.", "Give only the shelf label."),
        ("If you use {used} {part_word}, how many remain? Reply with the number only.",
         "Remove {used} {unit_word} from stock. State only the quantity left."),
        ("What is the {field}? If the card doesn't say, answer only “Not specified.”",
         "Report the {field}. If it is not recorded, respond with “Not specified.”"),
    ),
    ("validation", "tr"): (
        ("Bu fişte hangi kalem kodu geçiyor? Kodu tek başına ver.", "Fişteki konumu sadece etiketiyle belirt."),
        ("Listelenenlerden {used} tanesi ayrıldığında kaç tane kalır? Rakamla yanıtla.",
         "Sayımın ardından {used} adet tüketildi. Kalan miktarı sadece sayı olarak ver."),
        ("Fişe göre {field} nedir? Bilgi eksikse “Belirtilmemiş.” yaz.",
         "{field_cap} için fişte bir değer var mı? Yoksa yanıtın “Belirtilmemiş.” olsun."),
    ),
    ("validation", "en"): (
        ("Which item identifier appears on the slip? Return the identifier alone.",
         "Read the listed location and return just its label."),
        ("Set aside {used} {unit_word} from this count. How many are left? Give a numeral.",
         "After you consume {used} {unit_word}, return the remaining number without units."),
        ("According to the slip, what is the {field}? Write “Not specified.” if missing.",
         "Read the {field} from this slip. If absent, your reply should be “Not specified.”"),
    ),
}
MISSING = {"tr": ("tedarikçi", "birim fiyat", "teslim tarihi"), "en": ("supplier", "unit price", "delivery date")}
ABSENT = {"tr": "Belirtilmemiş.", "en": "Not specified."}


def encoded(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def scenario(split, i):
    ns = {"train": "K", "validation": "V"}[split]
    key = hashlib.sha256(f"{SCHEMA}/{split}/{i}".encode()).digest()
    stock = 5 + int.from_bytes(key[:2], "big") % 496
    used = stock if i % 11 == 0 else (1 if i % 7 == 2 else 1 + int.from_bytes(key[2:4], "big") % (stock - 1))
    return {"code": f"{ns}-{i:03d}", "shelf": f"{ns}{1 + key[4] % 8}-{1 + key[5] % 24:02d}",
            "stock": stock, "used": used}


def format_question(template, values, field):
    singular = values["used"] == 1
    return template.format(**values, field=field, field_cap=field.capitalize(),
                           part_word="part" if singular else "parts", unit_word="unit" if singular else "units")


def build(split):
    result = []
    for i in range(SIZES[split]):
        values = scenario(split, i)
        for j, family in enumerate(FAMILIES):
            lang = "en" if (i + j) % 3 == 0 else "tr"
            variant = i % 2
            field = MISSING[lang][(i // 3) % len(MISSING[lang])]
            card = CARDS[split, lang].format(**values)
            template = QUESTIONS[split, lang][j][variant]
            query = format_question(template, values, field)
            answer = (values["shelf" if variant else "code"] if family == "lookup" else
                      str(values["stock"] - values["used"]) if family == "remaining" else ABSENT[lang])
            result.append({
                "id": f"{split}/{i:03d}/{family}", "scenario_id": f"{split}/{i:03d}",
                "template_id": f"{split}/{lang}/{family}/{variant}", "language": lang, "family": family,
                "messages": [{"role": "user", "content": card + "\n\n" + query},
                             {"role": "assistant", "content": answer}],
            })
    return result


def jsonlines(rows):
    return b"".join(encoded(row) + b"\n" for row in rows)


def candidates():
    splits = {name: build(name) for name in SIZES}
    queue = []
    for split, rows in splits.items():
        for lang in LANGS:
            for family in FAMILIES:
                pool = [r for r in rows if r["language"] == lang and r["family"] == family]
                # Four independent strata (language x split), with one example per intent.
                sample = min(pool, key=lambda r: digest(encoded(r["id"])))
                queue.append({"split": split, "decision": "pending", **sample})
    files = {f"{k}.jsonl": jsonlines(v) for k, v in splits.items()}
    files["human_review.jsonl"] = jsonlines(queue)
    manifest = {
        "schema": SCHEMA, "status": STATUS, "generation": "local deterministic project-authored templates and typed fictional values; AI-assisted",
        "external_sources": [], "privileged_or_private_inputs": False, "human_quality_review": "pending",
        "usage_status": "private candidate only; no authorization for training or distribution",
        "scope": "short stock-card lookup, subtraction and explicit missing information; not broad dialogue, accounting, or pretraining",
        "split_method": "disjoint fictional scenarios, namespaces, layouts and question templates; shared task definitions and some answers",
        "final_test": "none here; use a separately frozen external comparison, not these validation rows, for generalization claims",
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "outputs": {n: {"bytes": len(v), "sha256": digest(v)} for n, v in files.items()},
        "counts": {k: {"rows": len(rows), "language": dict(Counter(r["language"] for r in rows)),
                       "family": dict(Counter(r["family"] for r in rows))} for k, rows in splits.items()},
        "review_queue": {"rows": len(queue), "sampling": "one deterministic case per split/language/family; not a comprehensive review"},
    }
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True).encode() + b"\n"
    return files


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new private directory outside a Git working tree")
    target = parser.parse_args(argv).output.resolve()
    parent = next(p for p in (target, *target.parents) if p.is_dir())
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env["LC_ALL"] = "C"
    probe = subprocess.run(["git", "-C", str(parent), "rev-parse", "--is-inside-work-tree"],
                           env=env, capture_output=True, text=True)
    # Non-repository is the only permitted outcome; ambiguous Git failures stay closed.
    if probe.returncode == 0 or "not a git repository (or any of the parent directories)" not in probe.stderr:
        parser.error("generated candidate must stay outside Git working trees")
    files = candidates()
    # No overwrite/reuse of an earlier candidate. Materialize the manifest last.
    target.mkdir(parents=True, exist_ok=False, mode=0o700)
    for name, data in files.items():
        with (target / name).open("xb") as stream:
            stream.write(data)
    print(f"{STATUS}: 240 train + 48 validation; 12 queued review cases; no training started")


if __name__ == "__main__":
    main()
