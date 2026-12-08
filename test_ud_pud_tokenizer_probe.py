import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ud_pud_tokenizer_probe import evaluate, fingerprint


class ByteHFTokenizer:
    def encode(self, text, add_special_tokens=False):
        return SimpleNamespace(ids=list(text.encode("utf-8")))

    def decode(self, ids, skip_special_tokens=False):
        return bytes(ids).decode("utf-8")

    def token_to_id(self, token):
        return None


class ByteSentencePieceTokenizer:
    def encode(self, text, out_type=int):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8")

    def unk_id(self):
        return None


class PUDTokenizerProbeTest(unittest.TestCase):
    def test_exact_normalized_fingerprint(self):
        self.assertEqual(fingerprint("  İyi\tGünler! "), fingerprint("i\u0307yi günler!"))

    def test_hf_backend_counts_and_roundtrips_sentence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.conllu"
            path.write_text("""# sent_id = sample:1
# text = Merhaba!
1\tMerhaba\tmerhaba\tNOUN\t_\tCase=Nom\t0\troot\t_\tSpaceAfter=No
2\t!\t!\tPUNCT\t_\t_\t1\tpunct\t_\t_
""", encoding="utf-8")
            result, per_sentence = evaluate(ByteHFTokenizer(), path)
        self.assertEqual(result["sentences"], 1)
        self.assertEqual(result["utf8_bytes"], 8)
        self.assertEqual(result["tokens"], 8)
        self.assertEqual(result["roundtrip_failures"], 0)
        self.assertEqual(result["feature_count_buckets"]["1"]["words"], 1)
        self.assertEqual(per_sentence[0]["words"], 2)

    def test_sentencepiece_backend_counts_and_roundtrips_sentence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.conllu"
            path.write_text("""# sent_id = sample:1
# text = İyi günler.
1\tİyi\tiyi\tADJ\t_\t_\t0\troot\t_\t_
2\tgünler\tgün\tNOUN\t_\tNumber=Plur\t1\tobj\t_\tSpaceAfter=No
3\t.\t.\tPUNCT\t_\t_\t1\tpunct\t_\t_
""", encoding="utf-8")
            result, _ = evaluate(ByteSentencePieceTokenizer(), path, sentencepiece=True)
        self.assertEqual(result["sentences"], 1)
        self.assertEqual(result["roundtrip_failures"], 0)
        self.assertEqual(result["feature_count_buckets"]["1"]["words"], 1)


if __name__ == "__main__":
    unittest.main()
