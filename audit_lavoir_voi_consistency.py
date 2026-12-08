#!/usr/bin/env python3
"""Check whether repeated Lavoir evidence states retain the same oracle VOI."""
import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def audit_file(path, tolerance=1e-8):
    groups = defaultdict(lambda: defaultdict(list))
    rows = 0
    negative_values = 0
    with path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                evidence = row['evidence']
                voi = row['oracle_voi']
                if not isinstance(evidence, dict) or not isinstance(voi, dict):
                    raise ValueError
                key = json.dumps(evidence, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
                for slot, raw_value in voi.items():
                    value = float(raw_value)
                    if not math.isfinite(value):
                        raise ValueError
                    groups[key][slot].append(value)
                    negative_values += value < -tolerance
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{path}:{line_number}: invalid evidence/oracle_voi') from exc
            rows += 1

    compared_ranges = [max(values) - min(values)
                       for slots in groups.values() for values in slots.values()
                       if len(values) > 1]
    varying_ranges = [spread for spread in compared_ranges if spread > tolerance]
    return {
        'file': path.name,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'rows': rows,
        'unique_evidence_states': len(groups),
        'evidence_states_with_repeated_slots': sum(
            any(len(values) > 1 for values in slots.values()) for slots in groups.values()),
        'same_evidence_slot_groups_compared': len(compared_ranges),
        'same_evidence_slot_groups_with_variation': len(varying_ranges),
        'oracle_voi_values_in_varying_groups': sum(
            len(values) for slots in groups.values() for values in slots.values()
            if len(values) > 1 and max(values) - min(values) > tolerance),
        'negative_oracle_voi_values': negative_values,
        'mean_within_group_range_when_varied': (
            sum(varying_ranges) / len(varying_ranges) if varying_ranges else 0.0),
        'max_within_group_range': max(varying_ranges, default=0.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = {
        'method': 'Within each file, group rows by exact canonical JSON evidence and compare oracle_voi values for slots present in multiple rows.',
        'tolerance': 1e-8,
        'published_semantics': {
            'dataset_card': 'https://huggingface.co/datasets/moganai/lavoir-dialogues-tr/tree/c3131e58f600d054d07817f39920128071057d50',
            'paper': 'https://arxiv.org/abs/2609.30706',
            'paper_definition': 'Expected increase in correct-unit posterior, averaging over profiles compatible with evidence and the answer simulator.',
        },
        'interpretation': 'Under the publisher-described schema/evidence-only exact VOI semantics, the same evidence and workflow should yield the same slot value. Variation is a consistency signal, not proof of which field-generation step caused it.',
        'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'files': [audit_file(path) for path in args.files],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
