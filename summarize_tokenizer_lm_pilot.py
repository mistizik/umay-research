#!/usr/bin/env python3
"""Aggregate matched multi-seed tokenizer language-model pilot reports."""
import argparse, hashlib, json, math, random
from pathlib import Path


MATCHED_FIELDS = ('script_sha256', 'train_sha256', 'validation_sha256', 'tokenizer_fit', 'tokenizer_sha256',
                  'steps_per_model', 'budget_mode', 'target_train_sequence_tokens_per_model',
                  'target_train_prediction_tokens_per_model', 'seed', 'batch_size',
                  'tokenizer_vocab_size', 'model_vocab_size', 'learning_rate', 'device',
                  'torch', 'cuda', 'transformers', 'tokenizers', 'sentencepiece', 'diagnostic')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_hierarchical_bootstrap(candidate, reference, seed=42, iterations=2000):
    if len(candidate) != len(reference) or not candidate or iterations < 1:
        raise ValueError('Paired scores need matching non-empty seed lists and positive iterations')
    document_counts = {len(run) for run in candidate + reference}
    if len(document_counts) != 1 or 0 in document_counts:
        raise ValueError('Every paired run must contain the same non-empty document sequence')
    seeds, documents = len(candidate), next(iter(document_counts))
    per_seed = [sum(a - b for a, b in zip(c, r)) / documents
                for c, r in zip(candidate, reference)]
    rng, samples = random.Random(seed), []
    for _ in range(iterations):
        sampled_seeds = [rng.randrange(seeds) for _ in range(seeds)]
        run_means = []
        for run in sampled_seeds:
            delta = sum(candidate[run][i] - reference[run][i]
                        for i in (rng.randrange(documents) for _ in range(documents)))
            run_means.append(delta / documents)
        samples.append(sum(run_means) / seeds)
    samples.sort()
    low = samples[int((iterations - 1) * 0.025)]
    high = samples[int((iterations - 1) * 0.975)]
    return {'reference': 'bpe', 'documents_per_seed': documents, 'seeds': seeds,
            'delta_bits_per_byte_by_seed': per_seed,
            'mean_delta_bits_per_byte': sum(per_seed) / seeds,
            'hierarchical_bootstrap_95_percentile_interval': [low, high],
            'bootstrap_iterations': iterations, 'bootstrap_seed': seed}


def summarize(paths):
    reports = [(path, json.loads(path.read_text(encoding='utf8'))) for path in paths]
    if len(reports) < 2: raise ValueError('At least two seed reports are required')
    first = reports[0][1]
    if first.get('budget_mode') != 'fixed_tokens': raise ValueError('Only matched fixed-token runs can be aggregated')
    if not first.get('script_sha256'): raise ValueError('Reports must identify the experiment script')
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
            document_scores_available = all(
                'document_bits_per_byte' in run['results'][candidate]['diagnostic_groups'][group]
                for _, run in reports for candidate in candidates for group in diag_names)
        for _, report in reports:
            metrics = report['results'][candidate]['groups'].values()
            nll = sum(item['negative_log_likelihood'] for item in metrics)
            byte_count = sum(item['bytes'] for item in metrics)
            overall_values.append(nll / (math.log(2) * byte_count))
        candidate_result = {
            'overall_bits_per_byte_by_seed': overall_values,
            'overall_bits_per_byte_mean': sum(overall_values)/len(overall_values),
            'overall_bits_per_byte_population_sd': math.sqrt(sum((v-sum(overall_values)/len(overall_values))**2 for v in overall_values)/len(overall_values)),
            'groups': group_results,
            **({'diagnostic_groups': diagnostic_groups} if diagnostic_groups is not None else {}),
            'training_source_document_bytes_touched_by_seed': [
                report['results'][candidate].get('train_source_document_bytes_touched',
                                                  report['results'][candidate].get('train_source_bytes'))
                for _, report in reports]}
        if diagnostic_groups is not None and document_scores_available and candidate != 'bpe':
            candidate_result['diagnostic_paired_bootstrap_vs_bpe'] = {
                group: paired_hierarchical_bootstrap(
                    [report['results'][candidate]['diagnostic_groups'][group]['document_bits_per_byte']
                     for _, report in reports],
                    [report['results']['bpe']['diagnostic_groups'][group]['document_bits_per_byte']
                     for _, report in reports], seed=42 + index)
                for index, group in enumerate(sorted(diagnostic_groups))}
        results[candidate] = candidate_result
    return {'purpose': 'three-seed exploratory tokenizer/LM summary with paired hierarchical-bootstrap intervals for the fixed diagnostic; not a tokenizer selection or generalization claim',
            'source_document_bytes_measure': 'sum of full source-document UTF-8 bytes for every document contributing training tokens; in fixed_tokens mode the final document may be only partly tokenized, so this is an upper bound on text bytes consumed',
            'aggregation_script_sha256': digest(Path(__file__)),
            'source_reports': {path.name: digest(path) for path, _ in reports},
            'seeds': seeds,
            'matched_setup': {key: first.get(key) for key in MATCHED_FIELDS if key != 'seed'},
            'results': results,
            'limitations': ['The model and corpus are exploratory and small; validation is synthetic-heavy and has only three English documents.',
                            'Only three training seeds were used; hierarchical bootstrap intervals describe resampling within this fixed diagnostic set and these runs, not model-level generalization.',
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
