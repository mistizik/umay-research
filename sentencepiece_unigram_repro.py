#!/usr/bin/env python3
"""Repeat seeded SentencePiece Unigram training and compare artifacts without retaining text."""
import argparse, hashlib, json, platform, subprocess, sys, tempfile
from pathlib import Path

from verify_corpus import verify

ROOT = Path(__file__).resolve().parent
VOCAB_SIZE = 8000
SEED = 42


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def train(input_path, prefix, seed):
    import sentencepiece as spm
    options = dict(
        input=str(input_path), model_prefix=str(prefix), model_type='unigram',
        vocab_size=VOCAB_SIZE, hard_vocab_limit=False, character_coverage=1.0,
        byte_fallback=True, normalization_rule_name='identity', add_dummy_prefix=False,
        remove_extra_whitespaces=False, shuffle_input_sentence=False, num_threads=1,
        minloglevel=2)
    if hasattr(spm, 'set_random_generator_seed'):
        spm.set_random_generator_seed(seed)
    else:
        options['random_seed'] = seed
    spm.SentencePieceTrainer.train(**options)


def canonical_model_hash(path):
    import sentencepiece as spm
    from sentencepiece import sentencepiece_model_pb2 as pb
    model = pb.ModelProto.FromString(spm.SentencePieceProcessor(model_file=str(path)).serialized_model_proto())
    model.trainer_spec.ClearField('input')
    model.trainer_spec.ClearField('model_prefix')
    return hashlib.sha256(model.SerializeToString(deterministic=True)).hexdigest()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '_train':
        train(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True, help='New directory under data/')
    parser.add_argument('--report', type=Path, required=True, help='New JSON report under reports/')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    verify(args.corpus)
    if not args.output_dir.resolve().is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Model artifacts must stay under data/')
    if not args.report.resolve().is_relative_to((ROOT / 'reports').resolve()):
        raise ValueError('Report must stay under reports/')
    if args.report.exists():
        raise FileExistsError(args.report)
    args.output_dir.mkdir(parents=True, exist_ok=False)

    with tempfile.TemporaryDirectory(prefix='spm-unigram-', dir=args.output_dir.parent) as temporary:
        temp = Path(temporary)
        train_path = temp / 'train.txt'
        with (args.corpus / 'train.jsonl').open(encoding='utf-8') as source, train_path.open('w', encoding='utf-8') as target:
            for line in source:
                text = json.loads(line)['text'].replace('\r', ' ').replace('\n', ' ')
                target.write(text + '\n')
        for name in ('first', 'second'):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), '_train', str(train_path),
                            str(args.output_dir / name), str(args.seed)], check=True)
        validation_path = args.corpus / 'validation.jsonl'
        rows = [json.loads(line) for line in validation_path.read_text(encoding='utf-8').splitlines()]
        import sentencepiece as spm
        import google.protobuf
        models = [spm.SentencePieceProcessor(model_file=str(args.output_dir / f'{name}.model'))
                  for name in ('first', 'second')]
        vocabularies = [[(model.id_to_piece(i), model.get_score(i)) for i in range(model.get_piece_size())]
                        for model in models]
        changes = {'documents': len(rows), 'different_token_ids': 0, 'different_piece_strings': 0,
                   'different_token_counts': 0, 'different_decoded_text': 0}
        groups = {}
        for row in rows:
            text = row['text']
            encoded = [model.encode(text, out_type=int) for model in models]
            pieces = [model.encode(text, out_type=str) for model in models]
            changes['different_token_ids'] += encoded[0] != encoded[1]
            changes['different_piece_strings'] += pieces[0] != pieces[1]
            changes['different_token_counts'] += len(encoded[0]) != len(encoded[1])
            changes['different_decoded_text'] += models[0].decode(encoded[0]) != models[1].decode(encoded[1])
            key = row['language'] + ':' + row['kind']
            group = groups.setdefault(key, {'documents': 0, 'bytes': 0, 'tokens': [0, 0],
                                             'unknown_tokens': [0, 0], 'roundtrip_failures': [0, 0]})
            group['documents'] += 1
            group['bytes'] += len(text.encode('utf-8'))
            for i in range(2):
                group['tokens'][i] += len(encoded[i])
                group['unknown_tokens'][i] += encoded[i].count(models[i].unk_id())
                group['roundtrip_failures'][i] += models[i].decode(encoded[i]) != text
        report = {
            'purpose': 'fresh-process reproducibility diagnostic for SentencePiece Unigram; not tokenizer selection',
            'script_sha256': digest(Path(__file__)), 'corpus': args.corpus.name,
            'train_jsonl_sha256': digest(args.corpus / 'train.jsonl'),
            'prepared_training_text_sha256': digest(train_path),
            'validation_sha256': digest(validation_path),
            'python_version': platform.python_version(), 'sentencepiece_version': spm.__version__,
            'protobuf_version': google.protobuf.__version__,
            'seed': args.seed,
            'seed_api': 'sentencepiece.set_random_generator_seed' if hasattr(spm, 'set_random_generator_seed') else 'SentencePiece TrainerSpec random_seed',
            'training_text_preparation': 'Each JSONL text has CR and LF characters replaced by spaces and is written as one line.',
            'training_options': {'model_type': 'unigram', 'vocab_size': VOCAB_SIZE,
                'character_coverage': 1.0, 'byte_fallback': True, 'normalization': 'identity',
                'add_dummy_prefix': False, 'remove_extra_whitespaces': False,
                'shuffle_input_sentence': False, 'num_threads': 1},
            'models': {name: {'model_sha256': digest(args.output_dir / f'{name}.model'),
                              'vocab_sha256': digest(args.output_dir / f'{name}.vocab'),
                              'canonical_model_sha256_without_input_and_output_prefix': canonical_model_hash(args.output_dir / f'{name}.model')}
                       for name in ('first', 'second')},
            'same_piece_ids_and_scores': vocabularies[0] == vocabularies[1],
            'same_canonical_model': canonical_model_hash(args.output_dir / 'first.model') == canonical_model_hash(args.output_dir / 'second.model'),
            'validation_changes': changes, 'validation_metrics_by_group': groups,
            'limitations': ['One corpus, one seed, one SentencePiece/library/platform combination; cross-version reproducibility is not established.',
                'The validation split is a tokenizer diagnostic, not an independent quality benchmark.',
                'This pretokenization/normalization differs from the Hugging Face byte-level candidates and is not a direct algorithm-only comparison.',
                'Training data rights and privacy are not approved by this run.']}
    with args.report.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'report': str(args.report), 'models': report['models'],
                      'same_piece_ids_and_scores': report['same_piece_ids_and_scores'],
                      'same_canonical_model': report['same_canonical_model'],
                      'validation_changes': changes}, ensure_ascii=False))


if __name__ == '__main__':
    main()
