import json, tempfile, unittest
from pathlib import Path
from copy import deepcopy
from summarize_tokenizer_lm_pilot import paired_hierarchical_bootstrap, summarize


def report(seed, train='train', bpb=2.0):
    return {'purpose':'pilot', 'script_sha256':'script', 'seed':seed, 'train_sha256':train, 'validation_sha256':'validation',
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
    def test_paired_bootstrap_keeps_doc_and_seed_pairs(self):
        result=paired_hierarchical_bootstrap([[1,2],[2,3]],[[2,3],[3,4]],iterations=100)
        self.assertEqual(result['delta_bits_per_byte_by_seed'],[-1.0,-1.0])
        self.assertEqual(result['hierarchical_bootstrap_95_percentile_interval'],[-1.0,-1.0])
        self.assertEqual(result['documents_per_seed'],2)

    def test_paired_bootstrap_rejects_unpaired_inputs(self):
        with self.assertRaisesRegex(ValueError,'same non-empty document sequence'):
            paired_hierarchical_bootstrap([[1,2]],[[2]])

    def test_summary_reports_paired_document_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); paths=[]
            for seed in (42,43):
                data=report(seed)
                data['tokenizer_sha256']['wordpiece']='sha2'
                candidate=deepcopy(data['results']['bpe'])
                candidate['groups']['tr:wiki']['bits_per_byte'] += 0.5
                candidate['groups']['tr:wiki']['negative_log_likelihood'] += 0.5*20*0.6931471805599453
                candidate['diagnostic_groups']['tr:external']['document_bits_per_byte']=[1.0,3.0,5.0]
                data['results']['bpe']['diagnostic_groups']['tr:external']['document_bits_per_byte']=[2.0,4.0,6.0]
                data['results']['wordpiece']=candidate
                path=root/f'{seed}.json'; path.write_text(json.dumps(data)); paths.append(path)
            result=summarize(paths)
            paired=result['results']['wordpiece']['diagnostic_paired_bootstrap_vs_bpe']['tr:external']
            self.assertEqual(paired['delta_bits_per_byte_by_seed'],[-1.0,-1.0])
            self.assertEqual(paired['hierarchical_bootstrap_95_percentile_interval'],[-1.0,-1.0])

    def test_aggregates_matched_seed_reports_and_rejects_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); paths=[]
            for seed,bpb in ((42,2.0),(43,4.0)):
                data=report(seed,bpb=bpb)
                if seed == 42:
                    data['results']['bpe']['train_source_document_bytes_touched'] = 10
                path=root/f'{seed}.json'; path.write_text(json.dumps(data))
                paths.append(path)
            result=summarize(paths)
            self.assertEqual(result['seeds'],[42,43])
            self.assertEqual(result['results']['bpe']['overall_bits_per_byte_mean'],3.0)
            self.assertEqual(result['results']['bpe']['groups']['tr:wiki']['values'],[2.0,4.0])
            self.assertEqual(result['results']['bpe']['diagnostic_groups']['tr:external']['values'],[3.0,5.0])
            self.assertEqual(result['results']['bpe']['training_source_document_bytes_touched_by_seed'],[10,10])
            self.assertIn('upper bound on text bytes consumed',result['source_document_bytes_measure'])
            bad=root/'bad.json'; bad.write_text(json.dumps(report(44,train='other')))
            with self.assertRaisesRegex(ValueError,'same corpus'):
                summarize([paths[0],bad])
            changed_script=report(44); changed_script['script_sha256']='other-script'
            bad_script=root/'bad-script.json'; bad_script.write_text(json.dumps(changed_script))
            with self.assertRaisesRegex(ValueError,'same corpus'):
                summarize([paths[0],bad_script])


if __name__ == '__main__': unittest.main()
