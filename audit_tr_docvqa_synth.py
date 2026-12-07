#!/usr/bin/env python3
"""Audit TR-DocVQA-Synth source-value labels, split links, and financial arithmetic."""
import argparse, csv, hashlib, json, re
from collections import Counter
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path


SPLITS = ('train', 'val', 'test')
TYPES = ('invoice', 'contract', 'offer')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def rows(path):
    with path.open(encoding='utf8') as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid JSONL at {path}:{line_number}') from exc


def cents(value):
    return Decimal(str(value)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)


def offer_discount_delta_cents(item):
    gross = Decimal(str(item['quantity'])) * Decimal(str(item['unit_price']))
    expected = cents(gross * Decimal(str(item['discount_rate'])) / 100)
    return int((expected - cents(item['discount_amount'])) * 100)


def resolve_field(record, name):
    value = record
    for part in name.split('.'):
        if part == 'count' and isinstance(value, list):
            value = len(value)
        elif isinstance(value, dict) and part in value:
            value = value[part]
        else:
            return None
    return value


def numeric_answer(value):
    text = re.sub(r'[^0-9,.-]', '', str(value))
    if ',' in text:
        text = text.replace('.', '').replace(',', '.')
    elif text.count('.') > 1:
        text = text.replace('.', '')
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def answer_matches_source(value, answer):
    if not isinstance(answer, str):
        return False
    if str(value) == answer:
        return True
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        parsed = numeric_answer(answer)
        return parsed is not None and Decimal(str(value)) == parsed
    if isinstance(value, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
        try:
            expected = date.fromisoformat(value)
        except ValueError:
            return False
        for fmt in ('%d.%m.%Y', '%d/%m/%Y', '%d-%m-%Y'):
            try:
                if datetime.strptime(answer, fmt).date() == expected:
                    return True
            except ValueError:
                pass
        return False
    return None if isinstance(value, (dict, list)) or value is None else False


def audit(root):
    errors = Counter()
    doc_by_id, source_by_id, image_paths = {}, {}, set()
    questions_by_doc, seen_questions = Counter(), set()
    templates_by_split = {split: set() for split in SPLITS}
    question_texts_by_split = {split: set() for split in SPLITS}
    fields_by_split = {split: set() for split in SPLITS}
    answer_value_checks = Counter()
    doc_counts, question_counts, type_counts = Counter(), Counter(), Counter()
    hashes, manifest_paths = {}, set()

    for split in SPLITS:
        path = root / 'documents' / f'{split}_documents.jsonl'
        hashes[str(path.relative_to(root))] = digest(path)
        for row in rows(path):
            doc_id = row.get('document_id')
            if not doc_id or doc_id in doc_by_id:
                errors['duplicate_or_missing_document_id'] += 1
                continue
            if row.get('split') != split:
                errors['document_split_mismatch'] += 1
            if row.get('document_type') not in TYPES:
                errors['unknown_document_type'] += 1
            doc_by_id[doc_id] = row
            doc_counts[split] += 1
            type_counts[f'{split}:{row.get("document_type")}'] += 1
            image_paths.add(row.get('image_path'))

    for doc_type in TYPES:
        path = root / 'source_records' / f'{doc_type}s.jsonl'
        hashes[str(path.relative_to(root))] = digest(path)
        for row in rows(path):
            doc_id = row.get('document_id')
            if not doc_id or doc_id in source_by_id:
                errors['duplicate_or_missing_source_record_id'] += 1
                continue
            source_by_id[doc_id] = row
            if doc_id not in doc_by_id:
                errors['source_record_without_document'] += 1
            elif doc_by_id[doc_id].get('document_type') != doc_type:
                errors['source_record_type_mismatch'] += 1

    for split in SPLITS:
        path = root / 'annotations' / f'{split}.jsonl'
        hashes[str(path.relative_to(root))] = digest(path)
        for row in rows(path):
            question_counts[split] += 1
            qid, doc_id = row.get('question_id'), row.get('document_id')
            if not qid or qid in seen_questions:
                errors['duplicate_or_missing_question_id'] += 1
            seen_questions.add(qid)
            doc = doc_by_id.get(doc_id)
            source = source_by_id.get(doc_id)
            if doc is None or source is None:
                errors['annotation_without_document_or_source'] += 1
                continue
            if row.get('split') != split or doc.get('split') != split:
                errors['annotation_split_mismatch'] += 1
            if row.get('document_type') != doc.get('document_type'):
                errors['annotation_type_mismatch'] += 1
            if row.get('image_path') != doc.get('image_path'):
                errors['annotation_image_path_mismatch'] += 1
            if row.get('image_path') not in image_paths:
                errors['annotation_image_not_in_document_manifest'] += 1
            expected_answer = resolve_field(source, row.get('field', ''))
            if expected_answer is None:
                errors['annotation_field_missing_from_source_record'] += 1
            else:
                match = answer_matches_source(expected_answer, row.get('answer'))
                if match is True:
                    answer_value_checks['matched'] += 1
                elif match is False:
                    answer_value_checks['mismatched'] += 1
                else:
                    answer_value_checks['unverifiable_type'] += 1
            if not isinstance(row.get('question'), str) or not row['question'].strip() or not isinstance(row.get('answer'), str) or not row['answer'].strip():
                errors['empty_question_or_answer'] += 1
            if isinstance(row.get('question'), str) and isinstance(row.get('field'), str):
                templates_by_split[split].add((row['question'], row['field']))
                question_texts_by_split[split].add(row['question'])
                fields_by_split[split].add(row['field'])
            questions_by_doc[doc_id] += 1

    for doc_id, doc in doc_by_id.items():
        if doc_id not in source_by_id:
            errors['document_without_source_record'] += 1
        if questions_by_doc[doc_id] != doc.get('num_questions'):
            errors['document_question_count_mismatch'] += 1
    if set(doc_by_id) != set(source_by_id):
        errors['document_source_id_set_mismatch'] += 1

    manifest = root / 'manifests' / 'all_manifest.csv'
    hashes[str(manifest.relative_to(root))] = digest(manifest)
    with manifest.open(encoding='utf8', newline='') as stream:
        for row in csv.DictReader(stream):
            doc_id = row.get('document_id')
            if not doc_id or doc_id in manifest_paths:
                errors['duplicate_or_missing_manifest_document'] += 1
            manifest_paths.add(doc_id)
            doc = doc_by_id.get(doc_id)
            if doc is None or any(row.get(key) != doc.get(key) for key in ('split', 'document_type', 'image_path')):
                errors['manifest_document_mismatch'] += 1
    if manifest_paths != set(doc_by_id):
        errors['manifest_document_id_set_mismatch'] += 1

    arithmetic, discount_deltas = Counter(), Counter()
    for doc_type in ('invoice', 'offer'):
        for row in rows(root / 'source_records' / f'{doc_type}s.jsonl'):
            arithmetic[f'{doc_type}_documents'] += 1
            items = row.get('items', [])
            for item in items:
                arithmetic[f'{doc_type}_line_items'] += 1
                qty, price = Decimal(str(item['quantity'])), Decimal(str(item['unit_price']))
                gross = qty * price
                if doc_type == 'invoice':
                    arithmetic['invoice_line_total_mismatch'] += cents(gross) != cents(item['line_total'])
                    base = cents(item['line_total'])
                else:
                    arithmetic['offer_gross_mismatch'] += cents(gross) != cents(item['gross_line_total'])
                    delta_cents = offer_discount_delta_cents(item)
                    if delta_cents:
                        discount_deltas[str(delta_cents)] += 1
                    discount = cents(gross * Decimal(str(item['discount_rate'])) / 100)
                    arithmetic['offer_discount_mismatch'] += discount != cents(item['discount_amount'])
                    arithmetic['offer_line_total_mismatch'] += cents(gross - Decimal(str(item['discount_amount']))) != cents(item['line_total'])
                    base = cents(item['line_total'])
                vat = cents(base * Decimal(str(item['vat_rate'])) / 100)
                arithmetic[f'{doc_type}_vat_mismatch'] += vat != cents(item['vat_amount'])
                arithmetic[f'{doc_type}_line_total_with_vat_mismatch'] += cents(base + Decimal(str(item['vat_amount']))) != cents(item['total_with_vat'])
            if doc_type == 'invoice':
                arithmetic['invoice_subtotal_mismatch'] += cents(sum((Decimal(str(i['line_total'])) for i in items), Decimal(0))) != cents(row['subtotal'])
                arithmetic['invoice_vat_total_mismatch'] += cents(sum((Decimal(str(i['vat_amount'])) for i in items), Decimal(0))) != cents(row['vat_total'])
                arithmetic['invoice_grand_total_mismatch'] += cents(Decimal(str(row['subtotal'])) + Decimal(str(row['vat_total']))) != cents(row['grand_total'])
            else:
                arithmetic['offer_subtotal_mismatch'] += cents(sum((Decimal(str(i['gross_line_total'])) for i in items), Decimal(0))) != cents(row['subtotal'])
                arithmetic['offer_discount_total_mismatch'] += cents(sum((Decimal(str(i['discount_amount'])) for i in items), Decimal(0))) != cents(row['total_discount'])
                arithmetic['offer_net_total_mismatch'] += cents(Decimal(str(row['subtotal'])) - Decimal(str(row['total_discount']))) != cents(row['net_total'])
                arithmetic['offer_vat_total_mismatch'] += cents(sum((Decimal(str(i['vat_amount'])) for i in items), Decimal(0))) != cents(row['vat_total'])
                arithmetic['offer_grand_total_mismatch'] += cents(Decimal(str(row['net_total'])) + Decimal(str(row['vat_total']))) != cents(row['grand_total'])
            arithmetic[f'{doc_type}_payable_mismatch'] += cents(row['grand_total']) != cents(row['payable_amount'])

    template_overlaps = {f'{left}_{right}': len(templates_by_split[left] & templates_by_split[right])
                         for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test'))}
    return {'method': 'Join all public split annotations, document metadata, source records, and CSV manifest; validate IDs, splits, field references, image paths and declared QA counts. Match every answer against its source-record value exactly or with Turkish date/currency normalization. Count exact question/field templates shared between splits. Independently recompute invoice/offer line and total arithmetic with decimal half-up cents. No image pixels/OCR or real-world validity are assessed.',
            'input_sha256': dict(sorted(hashes.items())),
            'documents_by_split': dict(sorted(doc_counts.items())),
            'questions_by_split': dict(sorted(question_counts.items())),
            'documents_by_split_and_type': dict(sorted(type_counts.items())),
            'question_template_counts_by_split': {split: len(templates_by_split[split]) for split in SPLITS},
            'unique_question_text_counts_by_split': {split: len(question_texts_by_split[split]) for split in SPLITS},
            'unique_field_counts_by_split': {split: len(fields_by_split[split]) for split in SPLITS},
            'shared_question_field_template_counts': template_overlaps,
            'document_count': len(doc_by_id), 'source_record_count': len(source_by_id),
            'question_count': len(seen_questions), 'unique_image_path_count': len(image_paths),
            'structural_errors': dict(sorted(errors.items())),
            'answer_value_checks': dict(sorted(answer_value_checks.items())),
            'arithmetic_checks': dict(sorted(arithmetic.items())),
            'offer_discount_delta_cents': dict(sorted(discount_deltas.items())),
            'passed_structural_checks': not errors,
            'passed_source_value_checks': answer_value_checks['mismatched'] == 0 and answer_value_checks['unverifiable_type'] == 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Pinned dataset files in their original directory structure')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'passed_structural_checks': result['passed_structural_checks'],
                      'passed_source_value_checks': result['passed_source_value_checks'],
                      'documents': result['document_count'], 'questions': result['question_count'],
                      'structural_errors': result['structural_errors']}, ensure_ascii=False))


if __name__ == '__main__': main()
