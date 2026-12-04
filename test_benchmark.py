import unittest
from types import SimpleNamespace
from benchmark import evaluate

class EvaluationTest(unittest.TestCase):
    def test_grouped_metrics_track_unknown_and_roundtrip(self):
        class FakeTokenizer:
            def encode(self,text,add_special_tokens=False): return SimpleNamespace(ids=[1,2],tokens=['a','[UNK]'] if text in ('bozuk','[UNK]') else ['a','b'],offsets=[(0,0),(0,len(text))])
            def decode(self,ids,skip_special_tokens=False): return 'iyi'
        rows=[{'text':'iyi','language':'tr','kind':'chat'}, {'text':'bozuk','language':'tr','kind':'docs'}, {'text':'iyi','language':'en','kind':'wiki'}]
        r=evaluate(FakeTokenizer(),rows)
        self.assertEqual(r['tr']['documents'],2);self.assertEqual(r['tr']['unknown_tokens'],1);self.assertEqual(r['tr']['roundtrip_failures'],1)
        self.assertEqual(r['tr:docs']['documents'],1);self.assertEqual(r['en']['bytes'],3)
        literal=evaluate(FakeTokenizer(),[{'text':'[UNK]','language':'tr','kind':'code'}])
        self.assertEqual(literal['tr']['unknown_tokens'],0)

if __name__=='__main__':unittest.main()
