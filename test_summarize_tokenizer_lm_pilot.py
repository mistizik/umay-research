import json, tempfile, unittest
from pathlib import Path
from summarize_tokenizer_lm_pilot import summarize


def report(seed, train='train', bpb=2.0):
    return {'purpose':'pilot', 'seed':seed, 'train_sha256':train, 'validation_sha256':'validation',
            'tokenizer_fit':{}, 'tokenizer_sha256':{'bpe':'sha'}, 'steps_per_model':2,
            'budget_mode':'fixed_tokens', 'target_train_sequence_tokens_per_model':2048,
            'target_train_prediction_tokens_per_model':2046, 'batch_size':1, 'tokenizer_vocab_size':8,
            'model_vocab_size':10, 'learning_rate':0.1, 'device':'cpu', 'torch':'x', 'cuda':None,
            'transformers':'x', 'tokenizers':'x', 'sentencepiece':'x',
            'results':{'bpe':{'groups':{'tr:wiki':{'bits_per_byte':bpb,'documents':2,'bytes':20,'negative_log_likelihood':bpb*20*0.6931471805599453}},
                              'diagnostic_groups':{'tr:external':{'bits_per_byte':bpb+1,'documents':3,'bytes':30,'negative_log_likelihood':(bpb+1)*30*0.6931471805599453}},
                              'train_source_bytes':10}},
            'diagnostic':{'sha256':'diag','documents':3,'excluded':0}}


class SummarizePilotTest(unittest.TestCase):
    def test_aggregates_matched_seed_reports_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); paths=[]
            for seed,bpb in ((42,2.0),(43,4.0)):
                path=root/f'{seed}.json'; path.write_text(json.dumps(report(seed,bpb=bpb)))
                paths.append(path)
            result=summarize(paths)
            self.assertEqual(result['seeds'],[42,43])
            self.assertEqual(result['results']['bpe']['overall_bits_per_byte_mean'],3.0)
            self.assertEqual(result['results']['bpe']['groups']['tr:wiki']['values'],[2.0,4.0])
            self.assertEqual(result['results']['bpe']['diagnostic_groups']['tr:external']['values'],[3.0,5.0])
            bad=root/'bad.json'; bad.write_text(json.dumps(report(44,train='other')))
            with self.assertRaisesRegex(ValueError,'same corpus'):
                summarize([paths[0],bad])


if __name__ == '__main__': unittest.main()
