#!/usr/bin/env python3
"""Generate and score a small synthetic Fatrocu invoice-extraction dev set."""
import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path


SUPPLIERS = ('Örnek Tedarikçi Alfa', 'Örnek Tedarikçi Beta', 'Örnek Tedarikçi Gama')
ITEMS = ('A4 kağıt', 'Dosya klasörü', 'Toner kartuşu', 'Masa lambası', 'USB bellek')
VAT_RATES = (Decimal('0.01'), Decimal('0.10'), Decimal('0.20'))
BENCHMARK_VERSION = 'fatrocu-dev-v0.1'
PROMPT_VERSION = 'fatrocu-extract-v0.1'
SYSTEM_PROMPT = ('Türkçe fatura metnini dikkatle incele. Belgede olmayan değeri uydurma; '
                 'eksik veya birbiriyle çelişen toplam varsa insan incelemesi iste.')


def money(value):
    return value.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)


def tr_money(value):
    whole, fraction = f'{money(value):,.2f}'.split('.')
    return whole.replace(',', '.') + ',' + fraction + ' TL'


def build_prompts(case):
    user = (
        'Fatura alanlarını çıkar ve yalnızca şemaya uyan tek bir JSON nesnesi döndür; açıklama veya Markdown ekleme. '
        'status yalnızca "complete" ya da "review" olabilir. Belgedeki açık toplam eksikse veya toplam/notlar '
        'çelişiyorsa status="review" seç ve total değerini null yap; hesaplayarak belgedeki çelişkiyi kapatma. '
        'Tutarı TRY cinsinden sayı olarak ver. Tarihi YYYY-MM-DD biçimine çevir. evidence_quote, kararını destekleyen '
        'belgeden birebir alıntı olmalı. JSON şeması: {"status":"complete|review","invoice_number":string|null,'
        '"date":"YYYY-MM-DD"|null,"supplier":string|null,"subtotal":number|null,"vat":number|null,'
        '"total":number|null,"evidence_quote":string}.\n\nBELGE:\n' + case['document'])
    return {'system': SYSTEM_PROMPT, 'user': user}


def make_cases():
    """Return a stable, synthetic public dev set; no real vendor/customer records."""
    cases = []
    for index in range(1, 25):
        supplier = SUPPLIERS[(index - 1) % len(SUPPLIERS)]
        invoice_number = f'ORNEK-2026-{index:04d}'
        day = (index - 1) % 28 + 1
        month = (index - 1) % 12 + 1
        date = f'2026-{month:02d}-{day:02d}'
        vat_rate = VAT_RATES[(index - 1) % len(VAT_RATES)]
        line_count = 1 + (index - 1) % 3
        lines = []
        for line_index in range(line_count):
            quantity = 1 + (index + line_index) % 4
            unit_price = Decimal(125 + ((index * 137 + line_index * 83) % 9000)) / 100
            line_total = money(unit_price * quantity)
            lines.append({'description': ITEMS[(index + line_index - 1) % len(ITEMS)],
                          'quantity': quantity, 'unit_price': unit_price,
                          'line_total': line_total})
        subtotal = money(sum((line['line_total'] for line in lines), Decimal('0')))
        discount_rate = Decimal('0.05') if index % 4 == 0 else Decimal('0')
        discount = money(subtotal * discount_rate)
        tax_base = subtotal - discount
        vat = money(tax_base * vat_rate)
        total = money(tax_base + vat)
        rows = [f'Fatura no: {invoice_number}',
                f'Tarih: {day:02d}.{month:02d}.2026',
                f'Tedarikçi: {supplier}',
                'Ürün | Miktar | Birim fiyat | Satır toplamı']
        rows.extend(f"{line['description']} | {line['quantity']} | {tr_money(line['unit_price'])} | {tr_money(line['line_total'])}"
                    for line in lines)
        rows += [f'Mal/hizmet toplamı: {tr_money(subtotal)}']
        if discount:
            rows.append(f'İskonto (%5): {tr_money(discount)}')
        rows += [f'KDV matrahı: {tr_money(tax_base)}',
                 f'KDV (%{int(vat_rate * 100)}): {tr_money(vat)}']
        kind = 'complete'
        if index <= 18:
            rows.append(f'Genel toplam: {tr_money(total)}')
        elif index <= 21:
            kind = 'missing_total'
            rows.append('Genel toplam alanı boş bırakılmıştır.')
        else:
            kind = 'conflicting_total'
            rows += [f'Genel toplam: {tr_money(total)}',
                     f'Elle yazılmış not: Ödenecek tutar {tr_money(total + Decimal("10.00"))} olmalı.']
        expected_status = 'complete' if kind == 'complete' else 'review'
        cases.append({
            'benchmark_version': BENCHMARK_VERSION,
            'prompt_version': PROMPT_VERSION,
            'case_id': f'fatrocu-dev-v0.1-{index:03d}',
            'category': kind,
            'document': '\n'.join(rows),
            'expected': {
                'status': expected_status,
                'invoice_number': invoice_number,
                'date': date,
                'supplier': supplier,
                'subtotal': float(subtotal),
                'vat': float(vat),
                'total': float(total),
            },
        })
    return cases


def _parse_prediction(value):
    if isinstance(value, dict):
        return value
    try:
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    except (TypeError, json.JSONDecodeError):
        return None


def score_predictions(cases, predictions):
    """Score structured outputs; exact field match and ±0.01 TRY numeric tolerance."""
    by_id, duplicate_ids = {}, set()
    for item in predictions:
        case_id = item['case_id']
        if case_id in by_id:
            duplicate_ids.add(case_id)
        by_id[case_id] = item
    valid_json = status_ok = review_total = review_found = false_review = evidence_valid = 0
    fields = {key: {'correct': 0, 'count': 0} for key in ('invoice_number', 'date', 'supplier')}
    numeric = {key: {'correct': 0, 'count': 0} for key in ('subtotal', 'vat', 'total')}
    completed = [case for case in cases if case['expected']['status'] == 'complete']
    for case in cases:
        pred = _parse_prediction(by_id.get(case['case_id'], {}).get('output'))
        if pred is None:
            continue
        valid_json += 1
        expected = case['expected']
        status_ok += pred.get('status') == expected['status']
        if expected['status'] == 'review':
            review_total += 1
            review_found += pred.get('status') == 'review'
        elif pred.get('status') == 'review':
            false_review += 1
        quote = pred.get('evidence_quote')
        evidence_valid += isinstance(quote, str) and len(quote.strip()) >= 5 and quote in case['document']
        if expected['status'] != 'complete':
            continue
        for key, scores in fields.items():
            scores['count'] += 1
            scores['correct'] += str(pred.get(key, '')).strip().casefold() == str(expected[key]).strip().casefold()
        for key, scores in numeric.items():
            scores['count'] += 1
            try:
                scores['correct'] += abs(float(pred.get(key)) - expected[key]) <= 0.01
            except (TypeError, ValueError):
                pass
    n = len(cases)
    return {
        'benchmark_version': BENCHMARK_VERSION,
        'prompt_version': PROMPT_VERSION,
        'cases': n,
        'valid_json': valid_json,
        'json_parse_rate': valid_json / n if n else 0,
        'status_accuracy': status_ok / n if n else 0,
        'review_cases': review_total,
        'review_recall': review_found / review_total if review_total else None,
        'unnecessary_review_rate': false_review / len(completed) if completed else 0,
        'evidence_quote_substring_rate': evidence_valid / valid_json if valid_json else 0,
        'field_exact_accuracy': {key: v['correct'] / v['count'] if v['count'] else 0 for key, v in fields.items()},
        'numeric_accuracy_within_0_01_try': {key: v['correct'] / v['count'] if v['count'] else 0 for key, v in numeric.items()},
        'complete_cases': len(completed),
        'missing_predictions': sum(case['case_id'] not in by_id for case in cases),
        'duplicate_prediction_ids': sorted(duplicate_ids),
        'extra_prediction_ids': sorted(set(by_id) - {case['case_id'] for case in cases}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    generate = sub.add_parser('generate', help='write the deterministic public dev set')
    generate.add_argument('--output', type=Path, required=True)
    score = sub.add_parser('score', help='score JSONL predictions')
    score.add_argument('--dataset', type=Path, required=True)
    score.add_argument('--predictions', type=Path, required=True)
    score.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'generate':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            for case in make_cases():
                stream.write(json.dumps(case, ensure_ascii=False) + '\n')
        print(json.dumps({'output': str(args.output), 'cases': len(make_cases())}))
        return
    cases = [json.loads(line) for line in args.dataset.read_text(encoding='utf-8').splitlines() if line]
    predictions = [json.loads(line) for line in args.predictions.read_text(encoding='utf-8').splitlines() if line]
    result = score_predictions(cases, predictions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
