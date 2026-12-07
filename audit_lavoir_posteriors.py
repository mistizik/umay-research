#!/usr/bin/env python3
"""Recompute Lavoir posterior targets from pinned workflow schemas."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path


def profiles_for(schema):
    slots = {name: spec['values'] for name, spec in schema['slots'].items()
             if isinstance(spec.get('values'), dict)}
    if not slots or schema['rules'][-1].keys() != {'else'}:
        raise ValueError('expected categorical slots and a final else rule')
    for name, values in slots.items():
        if not values or any(not isinstance(p, (int, float)) or p < 0 for p in values.values()):
            raise ValueError(f'invalid prior for {name}')
        if not math.isclose(sum(values.values()), 1.0, abs_tol=1e-8):
            raise ValueError(f'prior for {name} does not sum to 1')

    profiles = []
    for values in itertools.product(*(tuple(v) for v in slots.values())):
        profile = dict(zip(slots, values))
        weight = math.prod(slots[name][value] for name, value in profile.items())
        unit = schema['rules'][-1]['else']
        for rule in schema['rules'][:-1]:
            if all(profile[name] in allowed for name, allowed in rule['if'].items()):
                unit = rule['unit']
                break
        profiles.append((profile, weight, unit))
    return slots, profiles


def posterior(schema, slots, profiles, evidence):
    if not isinstance(evidence, dict) or not set(evidence) <= set(slots):
        raise ValueError('evidence must use categorical schema slots')
    compatible = [(profile, weight, unit) for profile, weight, unit in profiles
                  if all(profile[name] in allowed for name, allowed in evidence.items())]
    denominator = sum(weight for _, weight, _ in compatible)
    if denominator <= 0:
        raise ValueError('evidence is impossible under schema priors')
    return {unit: sum(weight for _, weight, result in compatible if result == unit) / denominator
            for unit in schema['units']}


def audit(schema_path, data_path, tolerance=1e-8):
    schema = json.loads(schema_path.read_text(encoding='utf-8'))
    slots, profiles = profiles_for(schema)
    result = {'schema': schema_path.name, 'schema_sha256': hashlib.sha256(schema_path.read_bytes()).hexdigest(),
              'data': data_path.name, 'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
              'rows': 0, 'probabilities_compared': 0, 'mismatches': 0, 'max_absolute_error': 0.0}
    with data_path.open(encoding='utf-8') as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            try:
                expected = posterior(schema, slots, profiles, row['evidence'])
                target = row['target']
                if not isinstance(target, dict):
                    raise ValueError('target must be an object')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f'{data_path}:{line_number}: invalid row/schema') from exc
            if set(target) != set(expected):
                result['mismatches'] += max(len(set(target) ^ set(expected)), 1)
            for unit in set(target) & set(expected):
                try:
                    value = float(target[unit])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f'{data_path}:{line_number}: invalid row/schema') from exc
                if not math.isfinite(value):
                    raise ValueError(f'{data_path}:{line_number}: invalid row/schema')
                error = abs(value - expected[unit])
                result['probabilities_compared'] += 1
                result['max_absolute_error'] = max(result['max_absolute_error'], error)
                result['mismatches'] += error > tolerance
            result['rows'] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('schema', type=Path)
    parser.add_argument('data', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = {'method': 'Cartesian product of categorical slot priors, ordered first-match rules, and evidence conditioning.',
              'tolerance': 1e-8, 'audit_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'result': audit(args.schema, args.data)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
