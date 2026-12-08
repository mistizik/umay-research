import unittest
from tokenizers import Tokenizer, models, pre_tokenizers
from tokenizer_decoders import WORDPIECE_CONTINUATION_PREFIX, decoder_for


class DecoderTest(unittest.TestCase):
    def test_wordpiece_preserves_byte_level_whitespace_and_unicode(self):
        alphabet=pre_tokenizers.ByteLevel.alphabet()
        tokens=['[UNK]']+alphabet+[WORDPIECE_CONTINUATION_PREFIX+char for char in alphabet]
        tokenizer=Tokenizer(models.WordPiece({token:i for i,token in enumerate(tokens)},unk_token='[UNK]',
                                             continuing_subword_prefix=WORDPIECE_CONTINUATION_PREFIX))
        tokenizer.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder=decoder_for('wordpiece')
        self.assertNotIn(WORDPIECE_CONTINUATION_PREFIX, alphabet)
        for text in ('Bugün hava güzel.', '  Türkçe  metin\n satır', 'ç🙂!', '\n###', 'url ###'):
            with self.subTest(text=text):
                encoded=tokenizer.encode(text)
                self.assertNotIn('[UNK]',encoded.tokens)
                self.assertEqual(tokenizer.decode(encoded.ids,skip_special_tokens=False),text)

if __name__=='__main__': unittest.main()
