import unittest
from types import SimpleNamespace
from benchmark import evaluate, wordpiece_trainer, finalize_wordpiece
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizer_decoders import WORDPIECE_CONTINUATION_PREFIX, decoder_for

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

    def test_wordpiece_covers_unseen_bytes_without_matching_continuation_literals(self):
        tokenizer=Tokenizer(models.WordPiece(unk_token='[UNK]',max_input_chars_per_word=4096))
        tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder=decoder_for('wordpiece')
        tokenizer.train_from_iterator(['Türkçe English abc 123'] * 10, trainer=wordpiece_trainer(600))
        tokenizer=finalize_wordpiece(tokenizer)
        vocab=tokenizer.get_vocab()
        alphabet=pre_tokenizers.ByteLevel.alphabet()
        self.assertNotIn(WORDPIECE_CONTINUATION_PREFIX, alphabet)
        self.assertTrue(all(WORDPIECE_CONTINUATION_PREFIX+char in vocab for char in alphabet))
        for text in ('Emoji 🫠🚀👩🏽\u200d💻', 'a'*512, '##x ###', '\n###', 'Çığ İİ  ı\n', 'literal [UNK]'):
            with self.subTest(text=text):
                encoded=tokenizer.encode(text,add_special_tokens=False)
                self.assertEqual(tokenizer.decode(encoded.ids,skip_special_tokens=False),text)
                self.assertEqual(evaluate(tokenizer,[{'text':text,'language':'tr','kind':'test'}])['tr']['unknown_tokens'],0)
        self.assertIn('[UNK]',tokenizer.encode('a'*4097,add_special_tokens=False).tokens)

if __name__=='__main__':unittest.main()
