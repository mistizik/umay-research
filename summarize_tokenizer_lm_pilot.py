#!/usr/bin/env python3
"""Aggregate matched multi-seed tokenizer language-model pilot reports."""
import argparse, hashlib, json, math
from pathlib import Path


MATCHED_FIELDS = ('train_sha256', 'validation_sha256', 'tokenizer_fit', 'tokenizer_sha256',
                  'steps_per_model', 'budget_mode', 'target_train_sequence_tokens_per_model',
                  'target_train_prediction_tokens_per_model', 'seed', 'batch_size',
                  'tokenizer_vocab_size', 'model_vocab_size', 'learning_rate', 'device',
                  'torch', 'cuda', 'transformers', 'tokenizers', 'sentencepiece', 'diagnostic')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(paths):
    reports = [(path, json.loads(path.read_text(encoding='utf8'))) for path in paths]
    if len(reports) < 2: raise ValueError('At least two seed reports are required')
    first = reports[0][1]
    if first.get('budget_mode') != 'fixed_tokens': raise ValueError('Only matched fixed-token runs can be aggregated')
    seeds = [report.get('seed') for _, report in reports]
    if None in seeds or len(set(seeds)) != len(seeds): raise ValueError('Seed reports must have unique seed values')
    for _, report in reports[1:]:
        if any(report.get(key) != first.get(key) for key in MATCHED_FIELDS if key != 'seed'):
            raise ValueError('Reports do not share the same corpus, tokenizer, budget, and runtime')
        if report.get('purpose') != first.get('purpose'):
            raise ValueError('Reports have different purposes')
    candidates = set(first.get('results', {}))
    if not candidates or any(set(report.get('results', {})) != candidates for _, report in reports):
        raise ValueError('Reports do not contain the same tokenizer candidates')

    groups = set(first['results'][next(iter(candidates))]['groups'])
    for _, report in reports:
        for candidate in candidates:
            candidate_groups = report['results'][candidate]['groups']
            if set(candidate_groups) != groups: raise ValueError('Validation groups differ across runs')
            for group in groups:
                expected = first['results'][next(iter(candidates))]['groups'][group]
                actual = candidate_groups[group]
                if (actual['documents'], actual['bytes']) != (expected['documents'], expected['bytes']):
                    raise ValueError('Validation document or byte counts differ across candidates')

    def aggregate_groups(candidate_reports, group_names):
        result = {}
        for group in sorted(group_names):
            values = [report['groups'][group]['bits_per_byte'] for report in candidate_reports]
            mean = sum(values)/len(values)
            result[group] = {'values': values, 'mean': mean,
                             'population_sd': math.sqrt(sum((v-mean)**2 for v in values)/len(values)),
                             'documents_per_run': candidate_reports[0]['groups'][group]['documents'],
                             'bytes_per_run': candidate_reports[0]['groups'][group]['bytes']}
        return result

    results = {}
    for candidate in sorted(candidates):
        group_reports = [report['results'][candidate] for _, report in reports]
        group_results = aggregate_groups(group_reports, groups)
        overall_values = []
        diagnostic_groups = None
        if first.get('diagnostic'):
            diag_reports = [report['results'][candidate].get('diagnostic_groups') for _, report in reports]
            if any(not isinstance(value, dict) for value in diag_reports):
                raise ValueError('Diagnostic metrics are missing from a matched run')
            diag_names = set(diag_reports[0])
            if any(set(value) != diag_names for value in diag_reports):
                raise ValueError('Diagnostic groups differ across runs')
            for group in diag_names:
                expected = diag_reports[0][group]
                if any((value[group]['documents'], value[group]['bytes']) != (expected['documents'], expected['bytes'])
                       for value in diag_reports[1:]):
                    raise ValueError('Diagnostic document or byte counts differ across runs')
            diagnostic_groups = aggregate_groups([{'groups': value} for value in diag_reports], diag_names)
        for _, report in reports:
            metrics = report['results'][candidate]['groups'].values()
            nll = sum(item['negative_log_likelihood'] for item in metrics)
            byte_count = sum(item['bytes'] for item in metrics)
            overall_values.append(nll / (math.log(2) * byte_count))
        results[candidate] = {
            'overall_bits_per_byte_by_seed': overall_values,
            'overall_bits_per_byte_mean': sum(overall_values)/len(overall_values),
            'overall_bits_per_byte_population_sd': math.sqrt(sum((v-sum(overall_values)/len(overall_values))**2 for v in overall_values)/len(overall_values)),
            'groups': group_results,
            **({'diagnostic_groups': diagnostic_groups} if diagnostic_groups is not None else {}),
            'training_source_bytes_consumed_by_seed': [report['results'][candidate]['train_source_bytes'] for _, report in reports]}
    return {'purpose': 'three-seed exploratory tokenizer/LM pilot summary; not a tokenizer selection or statistical confidence claim',
            'aggregation_script_sha256': digest(Path(__file__)),
            'source_reports': {path.name: digest(path) for path, _ in reports},
            'seeds': seeds,
            'matched_setup': {key: first.get(key) for key in MATCHED_FIELDS if key != 'seed'},
            'results': results,
            'limitations': ['The model and corpus are exploratory and small; validation is synthetic-heavy and has only three English documents.',
                            'Three seeds are not a substitute for a larger, independent benchmark or confidence analysis.',
                            'Equal token budgets expose different raw-byte quantities by design; report both token budget and bytes consumed.',
                            'No training-data rights, privacy, model quality, or final tokenizer approval is implied.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to((Path(__file__).parent/'reports').resolve()):
        raise ValueError('Output must stay under reports/')
    report = summarize(args.reports)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'output': str(args.output), 'seeds': report['seeds'],
                      'candidates': {name: round(value['overall_bits_per_byte_mean'], 5)
                                     for name, value in report['results'].items()}}, ensure_ascii=False))


if __name__ == '__main__': main()
