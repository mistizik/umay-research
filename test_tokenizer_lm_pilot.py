import hashlib, json, math, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from transformers import GPT2Config, GPT2LMHeadModel
from tokenizer_lm_pilot import SentencePieceBackend, prepare, evaluate, select_training, select_fixed_bytes, pack_fixed_tokens, load_diagnostic


class PilotTest(unittest.TestCase):
    def test_sentencepiece_backend_matches_shared_tokenizer_interface(self):
        class FakeProcessor:
            def encode(self, text, out_type):
                self.encode_call=(text,out_type)
                return [1,2]
            def unk_id(self): return 0
            def get_piece_size(self): return 8000
            def decode(self, ids): return 'hello' if ids==[1,2] else ''
        processor=FakeProcessor(); model=SentencePieceBackend(processor)
        self.assertEqual(model.encode('hello').ids,[1,2])
        self.assertEqual(processor.encode_call,('hello',int))
        self.assertEqual(model.token_to_id('[UNK]'),0)
        self.assertEqual(model.get_vocab_size(),8000)
        self.assertEqual(model.decode([1,2]),'hello')

    def test_diagnostic_must_match_both_probe_and_corpus(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); probe=root/'probe.jsonl'
            probe.write_text(json.dumps({'id':'one','text':'a','language':'tr','kind':'sample'})+'\n')
            sha=hashlib.sha256(probe.read_bytes()).hexdigest()
            source={'files_sha256':{'train.jsonl':'aaa','validation.jsonl':'bbb'}}
            meta={'status':'complete','train_sha256':'aaa','validation_sha256':'bbb','probe_sha256':sha,'selected':1}
            (root/'manifest.json').write_text(json.dumps(meta))
            self.assertEqual(len(load_diagnostic(root,source)[0]),1)
            with self.assertRaisesRegex(ValueError,'different corpus'):
                load_diagnostic(root,{'files_sha256':{'train.jsonl':'other','validation.jsonl':'bbb'}})
            probe.write_text('changed')
            with self.assertRaisesRegex(ValueError,'altered'): load_diagnostic(root,source)

    def test_training_selection_is_bounded_and_reproducible(self):
        rows=list(range(20))
        self.assertEqual(select_training(rows,10,42),select_training(rows,10,42))
        self.assertNotEqual(select_training(rows,10,42),select_training(rows,10,43))
        self.assertEqual(rows,list(range(20)))
        with self.assertRaises(ValueError): select_training(rows,21,42)
        with self.assertRaises(ValueError): select_training(rows,0,42)

    def test_fixed_byte_selection_is_reproducible_and_within_budget(self):
        rows=[{'text':text,'bytes':size} for text,size in [('a',4),('b',3),('c',2)]]
        selected,consumed=select_fixed_bytes(rows,6,42)
        again,_=select_fixed_bytes(rows,6,42)
        self.assertEqual(selected,again)
        self.assertEqual(consumed,sum(row['bytes'] for row in selected))
        self.assertLessEqual(consumed,6)
        self.assertEqual(rows,[{'text':text,'bytes':size} for text,size in [('a',4),('b',3),('c',2)]])
        with self.assertRaisesRegex(ValueError,'smaller than every'):
            select_fixed_bytes(rows,1,42)
        with self.assertRaisesRegex(ValueError,'positive'):
            select_fixed_bytes(rows,0,42)

    def test_fixed_token_packing_uses_reserved_boundary_and_reports_consumption(self):
        rows=[{'ids':{'a':[1,2]},'bytes':3}, {'ids':{'a':[3,4,5]},'bytes':4}]
        blocks,documents,source_bytes=pack_fixed_tokens(rows,'a',steps=2,block_tokens=3,boundary=10)
        self.assertEqual([row['ids']['a'] for row in blocks],[[1,2,10],[3,4,5]])
        self.assertEqual((documents,source_bytes),(2,7))
        self.assertEqual(sum(len(row['ids']['a']) for row in blocks),6)

    def test_selects_same_complete_lossless_documents(self):
        class FakeTokenizer:
            def __init__(self, bad=False): self.bad=bad
            def encode(self, text, add_special_tokens=False):
                return SimpleNamespace(ids=[0] if self.bad and text=='bad' else list(range(1, len(text)+1)))
            def token_to_id(self, token): return 0
            def decode(self, ids, skip_special_tokens=False): return 'a'*len(ids)
        rows=[{'text':text,'language':'tr','kind':'example'} for text in ('aa','bad','aaaaa')]
        selected, excluded=prepare(rows, {'a':FakeTokenizer(), 'b':FakeTokenizer(True)},max_tokens=3)
        self.assertEqual((len(selected),excluded),(1,2))
        self.assertEqual(selected[0]['ids'],{'a':[1,2],'b':[1,2]})

    def test_bits_per_byte_includes_all_tokens_after_bos(self):
        class FakeModel:
            def eval(self): return self
            def __call__(self, input_ids, labels):
                self.ids=input_ids.tolist()[0]
                return SimpleNamespace(loss=torch.tensor(math.log(2)))
        model=FakeModel()
        rows=[{'ids':{'a':[1,2]},'bytes':2,'group':'tr:example'}]
        result=evaluate(model,rows,'a',0,torch.device('cpu'))
        self.assertEqual(model.ids,[0,1,2])
        self.assertAlmostEqual(result['tr:example']['bits_per_byte'],1.0,places=6)
        self.assertAlmostEqual(result['tr:example']['document_bits_per_byte'][0],1.0,places=6)

    def test_bits_per_byte_matches_explicit_shifted_cross_entropy(self):
        torch.manual_seed(42)
        model=GPT2LMHeadModel(GPT2Config(vocab_size=11,n_positions=8,n_embd=16,n_layer=1,n_head=2,bos_token_id=None,eos_token_id=None)).eval()
        ids=torch.tensor([[0,1,2,3]])
        with torch.inference_mode():
            logits=model(input_ids=ids).logits
            nll=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,11),ids[:,1:].reshape(-1),reduction='sum')
        row={'ids':{'a':[1,2,3]},'bytes':4,'group':'tr:example'}
        result=evaluate(model,[row],'a',0,torch.device('cpu'))
        self.assertAlmostEqual(result['tr:example']['bits_per_byte'],float(nll)/(4*math.log(2)),places=5)
