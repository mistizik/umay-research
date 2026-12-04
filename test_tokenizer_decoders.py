import unittest
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizer_decoders import decoder_for


class DecoderTest(unittest.TestCase):
    def test_wordpiece_preserves_byte_level_whitespace_and_unicode(self):
        alphabet=pre_tokenizers.ByteLevel.alphabet()
        tokens=['[UNK]']+alphabet+['##'+char for char in alphabet]
        tokenizer=Tokenizer(models.WordPiece({token:i for i,token in enumerate(tokens)},unk_token='[UNK]'))
        tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder=decoder_for('wordpiece')
        for text in ('Bugün hava güzel.', '  Türkçe  metin\n satır', 'ç🙂!'):
            with self.subTest(text=text):
                encoded=tokenizer.encode(text)
                self.assertNotIn('[UNK]',encoded.tokens)
                self.assertEqual(tokenizer.decode(encoded.ids,skip_special_tokens=False),text)

if __name__=='__main__': unittest.main()
