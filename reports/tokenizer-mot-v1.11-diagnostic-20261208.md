# MOT v1.11 dış kaynak tokenizer tanısı — 8 Aralık 2026

## Sonuç

Bu ilk ölçümdeki WordPiece dosyası `##` devam işaretinin ham ByteLevel metniyle çakışması nedeniyle İngilizce örneklemde üç geri-dönüş hatası verdi. Hata kaynağı belirlendi, `U+E000` devam işaretiyle yeni aday eğitildi ve aynı örneklemde yeniden ölçüldü; güncel sonuç için [düzeltme raporuna](tokenizer-mot-v1.11-sentinel-prefix-20261208.md) bakın. Aşağıdaki tablo ilk, artık eski kabul edilen adaya aittir.

Önceden eğitilmiş dört sabit 8.000-parçalı aday, MOT v1.11'den deterministik seçilen aynı 13.302 haber metninde kodlandı: 3.362 Türkçe ve 9.940 İngilizce. Örneklemde önceki tokenizer-fit korpusunun train/validation/test bölümleriyle sıfır birebir metin kesişimi bulundu. Her aday sıfır bilinmeyen token üretti. BPE dışındaki WordPiece, İngilizce örneklemde 3 tam geri-dönüş hatası verdi; BPE, iki Unigram uygulaması ve Türkçe WordPiece örneğinde hata yoktu.

| Aday | Türkçe token/UTF-8 bayt | İngilizce token/UTF-8 bayt |
|---|---:|---:|
| BPE | **0,27940** | **0,34764** |
| WordPiece | 0,28385 | 0,35328 |
| HF Unigram | 0,29382 | 0,36464 |
| SentencePiece Unigram | 0,29181 | 0,36183 |

Eşleştirilmiş doküman bootstrap'ında BPE'den fark (aday eksi BPE) her yöntemde pozitifti; 2.000 yinelemeli yüzde 95 aralıkları Türkçe WordPiece `[0,00432; 0,00459]`, İngilizce WordPiece `[0,00555; 0,00573]`, Türkçe HF Unigram `[0,01411; 0,01474]`, İngilizce HF Unigram `[0,01679; 0,01720]`, Türkçe SentencePiece `[0,01210; 0,01274]`, İngilizce SentencePiece `[0,01398; 0,01440]` oldu. Bu, bu örneklemde BPE'nin aynı metni daha az tokenla kodladığını gösterir; dil-modeli başarısını göstermez.

## Yorum ve sınırlamalar

Bu dış kaynak sonucu, önceki küçük BPE sıkıştırma bulgularıyla tutarlıdır ve denenen adaylar arasındaki metin/pipeline maliyetini daha geniş örneklemde gösterir. Önceki küçük morfoloji benchmarkında Unigram daha çok etiketli çekim sınırı bulmuş, küçük dil-modeli pilotunda SentencePiece Unigram daha düşük BPB vermişti. Ölçütler farklı sorulara cevap veriyor; tokenizer seçimi yapılmadı.

MOT yalnızca VOA haberidir; hash ile seçilmiş örneklem insan tarafından incelenmedi. BPE ve Unigram byte-level, SentencePiece identity normalizer/byte fallback, WordPiece ise özel whitespace/byte decoder kullanır; bu pratik pipeline kıyasıdır, algoritmaları tek başına izole etmez. Near-duplicate, çeviri eşleşmesi ve benchmark sızıntısı kapsam dışıdır. Kaynak/hak/mahremiyet durumu bu testle onaylanmaz.

Makine raporu arşiv, tokenizer, fit-korpus split, kütüphane ve script hash'lerini; her dil için belge/bayt/token sayılarını ve bootstrap aralıklarını taşır. Ham haber metinleri rapora yazılmaz. Üç hedefli test `test_benchmark_mot_tokenizers.py` altında geçti.

Yeniden üretim (yaklaşık birkaç dakika; yerel MOT arşivleri ve sabit tokenizer dosyaları gerekir):

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ps.sentencepiece ])' --command python benchmark_mot_tokenizers.py --tokenizers data/tokenizer-repro-20261207 --output reports/yeni-mot-tokenizer-tanisi.json
```

Tam metrikler ve hash'ler: [makinece okunur rapor](tokenizer-mot-v1.11-diagnostic-20261208-verified.json). Korpus kaynağı ve kabul sınırları: [MOT veri taraması](mot-v1.11-source-audit-20261208.md).
