import unittest
from types import SimpleNamespace
from baseline_tokenizers import compare, verify_backend


class BaselineTest(unittest.TestCase):
    def test_backend_disagreement_is_rejected(self):
        class Backend:
            def encode(self,text,add_special_tokens=False): return SimpleNamespace(ids=[1])
            def decode(self,ids,skip_special_tokens=False): return 'ok'
        class Public:
            backend_tokenizer=Backend()
            def encode(self,text,add_special_tokens=False): return [1]
            def decode(self,ids,skip_special_tokens=False,clean_up_tokenization_spaces=False): return 'ok'
        rows=[{'text':'x'}]
        self.assertEqual(verify_backend(Public(),rows),1)
        class Different(Public):
            def encode(self,text,add_special_tokens=False): return [2]
        with self.assertRaises(RuntimeError): verify_backend(Different(),rows)

    def test_unknown_not_reported_as_zero_when_not_configured(self):
        class Fake:
            def encode(self,text,add_special_tokens=False):
                return SimpleNamespace(ids=[1],tokens=['[UNK]'],offsets=[(0,len(text))])
            def decode(self,ids,skip_special_tokens=False): return 'decoded'
            def get_vocab_size(self,with_added_tokens=True): return 123
        row={'text':'gizli metin','language':'tr','kind':'test'}
        r=compare({'candidate':(Fake(),True),'baseline':(Fake(),False)},[row])
        self.assertEqual(r['candidate']['groups']['tr']['unknown_tokens'],1)
        self.assertIsNone(r['baseline']['groups']['tr']['unknown_tokens'])
        self.assertEqual(r['baseline']['groups']['tr']['roundtrip_failures'],1)
        self.assertNotIn('gizli metin',str(r))
