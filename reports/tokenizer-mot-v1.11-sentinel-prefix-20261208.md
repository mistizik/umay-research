# WordPiece devam işareti düzeltmesi ve MOT dış kaynak tekrar ölçümü — 8 Aralık 2026

## Hatanın nedeni ve düzeltme

İlk MOT ölçümündeki üç WordPiece geri-dönüş hatasının hepsi İngilizce makale gövdesinin `\n###` ile bitmesiyle ilişkiliydi. En küçük `\n###` girdisi de aynı kaybı verdi: eski `##` devam işareti ByteLevel metninin bir parçası olabiliyor, WordPiece decoder da baştaki iki `#` karakterini alt-parça işareti sanıp siliyordu.

WordPiece devam işaretini `U+E000` özel kullanım karakterine taşıdım. Bu karakter ByteLevel'in 256 sembollük alfabesinde bulunmuyor; test bunu doğruluyor. WordPiece eğiticisi ve decoder aynı sabiti kullanıyor. Yeni aday aynı 2.825 train / 367 validation belgesinde 8.000 parçalı sözlükle eğitildi; önceki tokenizer dosyaları değiştirilmedi.

## Dış kaynak tekrar ölçümü

Yeni WordPiece dahil dört tokenizer aynı, deterministik MOT örnekleminde yeniden ölçüldü: 3.362 Türkçe + 9.940 İngilizce haber, sıfır tam metin overlap'i. Dört adayın tamamında sıfır bilinmeyen token ve sıfır geri-dönüş hatası var.

| Aday | Türkçe token/UTF-8 bayt | İngilizce token/UTF-8 bayt |
|---|---:|---:|
| BPE | **0,27940** | **0,34764** |
| WordPiece — sentinel prefix | 0,28385 | 0,35328 |
| HF Unigram | 0,29382 | 0,36464 |
| SentencePiece Unigram | 0,29181 | 0,36183 |

WordPiece ile BPE arasındaki eşleştirilmiş doküman-bootstrap farkı (2.000 tekrar) Türkçe `[0,00432; 0,00459]`, İngilizce `[0,00555; 0,00573]` oldu. BPE bu örneklemde token verimliliği bakımından önde; bu dil modeli kalitesi veya nihai tokenizer kararı değildir. Önceki `##` WordPiece ölçümü tarihsel raporda bırakıldı ve yeni sonuçta kullanılmadı.

Kütüphane, veri split'i, script, fit raporu, tokenizer dosyaları ve arşiv hash'leri [makine raporunda](tokenizer-mot-v1.11-sentinel-prefix-20261208.json) sabitli. Fit raporunun ham metin içermeyen kopyası [burada](tokenizer-mot-sentinel-fit-20261208.json). Yerel tokenizer dosyaları ham eğitim örnekleri içerebileceği için Git'e eklenmedi; sabit corpus ve kodla yeniden eğitilebilir. Altı hedefli WordPiece/decoder/ölçüm testi geçti.

Tekrar üretim:

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ])' --command python benchmark.py --corpus data/corpus-20261206T094310Z --output data/tokenizer-repro-20261208-sentinel
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ps.sentencepiece ])' --command python benchmark_mot_tokenizers.py --tokenizers data/tokenizer-repro-20261208-sentinel --fit-report data/tokenizer-repro-20261208-sentinel/sonuclar.json --output reports/yeni-mot-tokenizer-tanisi.json
```

## Kalan sınırlar

MOT yalnız VOA haberlerini kapsar ve örneklem insan tarafından incelenmedi. Token/bayt ve geri-dönüş ölçümleri morfoloji, dil-modeli başarısı, Türkçe kalite, veri lisansı veya mahremiyet için kanıt değildir. BPE ve Unigram da farklı metin ön işleme hatları kullandığı için karşılaştırma algoritmaları tek başına izole etmez; tokenizer seçimi açık kalıyor.
