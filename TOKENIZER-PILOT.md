# Tokenizer pilotu — 4 Aralık 2026

Bu bir **altyapı ve küçük ölçekli ön deneydir**; yöntem veya model kalitesi hakkında nihai sonuç değildir. İlk koşuda WordPiece çözücüsünde hata bulundu, düzeltildi ve bu sayfadaki ikinci koşu sonuçları alındı. Bu ön deney test bölümünü kullandığı için bu bölüm artık bağımsız nihai test olarak sunulamaz. Diğer koşunun sonuçları karşılaştırmaya dahil değildir.

8 Aralık'ta dört aday, daha önce tokenizer-fit için kullanılmamış MOT v1.11 VOA haberlerinden hash ile seçilmiş 13.302 metinde ölçüldü. İlk WordPiece adayında `##` devam işareti metinle çakıştığı için üç İngilizce geri-dönüş hatası çıktı; devam işareti çakışmayan `U+E000` ile değiştirildi ve yeni WordPiece aynı örneklemde hatasız tekrarlandı. BPE token/UTF-8 bayt bakımından iki dilde de en düşük kaldı. Bu yalnız haber metnini paketleme/çözme tanısıdır; BPE'nin dil öğrenmesini veya nihai tokenizer seçimini kanıtlamaz. [Hata kaynağı ve yeni ölçüm](reports/tokenizer-mot-v1.11-sentinel-prefix-20261208.md), [ilk koşu](reports/tokenizer-mot-v1.11-diagnostic-20261208.md).

7 Aralık'ta `wiki50` dört-aday pilotu belge başına kayıplarla üç tohumda yeniden ölçüldü. [Düzeltilmiş bootstrap özeti](reports/tokenizer-lm-pilot-wiki50-fourway-docbootstrap-source-bytes-corrected-20261207.json) ve [tanı veri sızıntısı raporu](reports/tokenizer-wiki50-diagnostic-overlap-20261207.json) ayrı sonuçlardır; yöntem, bulgular ve sınırlamalar [rapor dizininde](reports/README.md) açıklanır. SentencePiece Unigram, yalnızca bu daha önce incelenmiş Wikisource tanısında BPE'den yaklaşık 0,023 bit/bayt düşük geldi. Aralık bu sabit 485 belge ve üç tohum için koşulludur; tokenizer seçimi veya genel Türkçe başarısı değildir.

Sonraki tekrarlanabilirlik araştırmasında `tokenizers 0.23.2` Unigram fit'inin token ID ve skorları yeni süreçte değişti; SentencePiece `0.2.1` ise sabit RNG seed'i ve tek iş parçacığıyla aynı korpusta iki ayrı süreç arasında aynı token-ID/skor tablosunu verdi. [Ayrıntılı rapor ve tekrar komutu](reports/README.md#seeded-sentencepiece-unigram-reproducibility). Bu yalnız tokenizer eğitim artefaktının tekrarıdır; Hugging Face byte-level adaylarıyla ön işleme farkı ve küçük korpus nedeniyle seçim ya da model kalitesi sonucu değildir.

Seeded SentencePiece tokenizer'ı aynı validation metninde 8k sözlüklü BPE, WordPiece ve HF Unigram adaylarıyla ayrıca karşılaştırıldı ([rapor ve metrikler](reports/README.md#four-tokenizer-backend-validation-comparison)). BPE bu küçük testte token/UTF-8 bayt bakımından en düşük değeri verdi; farklı pretokenization ayarları nedeniyle bunu algoritma üstünlüğü veya tokenizer kararı saymıyoruz.

8 Aralık'ta dört sabit tokenizer, eğitimde ve önceki tokenizer pilotlarında kullanılmamış UD Turkish-PUD testindeki 1.000 cümlede ölçüldü. BPE'nin UTF-8 bayt başına token sayısı en düşük çıktı; eşleştirilmiş cümle bootstrap aralıkları diğer üçünü de bu metin örnekleminde daha yüksek buldu. Sonuç yalnızca çevrilmiş haber/Wikipedia metninde token verimidir. PUD'nin tamamı resmi test olarak kullanılmıştır; artık yöntem/tokenizer ayarlamak için kullanılmamalıdır. Bu nihai tokenizer seçimi veya dil modeli kalitesi kanıtı değildir. [Sabit kaynak, ölçüm, hash'ler ve sınırlar](reports/ud-pud-tokenizer-test-20261208.json).

### Kanıtların birlikte okunması — 8 Aralık 2026

| Ölçüm | BPE | HF Unigram | Ne gösteriyor |
|---|---:|---:|---|
| UD BOUN test, token/UTF-8 bayt | 0,4011 | 0,4316 | BPE daha sıkı paketliyor. |
| UD PUD test, token/UTF-8 bayt | 0,2813 | 0,2954 | BPE burada da daha sıkı; çevrilmiş haber/Wikipedia metnine özgü tek bir dış tanı. |
| TWT dev, web/wiki morfem-sınırı recall | 0,7538 / 0,7473 | 0,8052 / 0,7815 | Unigram daha çok etiketli çekim sınırı buluyor; bu sınır proxy'si, model başarısı değil. |
| Küçük LM, UD BOUN dev, bit/UTF-8 bayt | 3,347 ± 0,014 | 3,293 ± 0,006 | Bu pilotta daha düşük kayıp HF Unigram'da; eşleştirilmiş fark −0,0667, %95 bootstrap aralığı [−0,0913; −0,0457]. |

Kararlar görev ölçütüne göre değişiyor: sıkıştırma BPE'yi, bu küçük morfoloji ve BOUN dil-modeli pilotları HF Unigram'ı destekliyor. Bu yüzden şu aşamada BPE ve HF Unigram'ı ana adaylar olarak tut; WordPiece'e dair avantaj kanıtı yok. SentencePiece Unigram'ın yeniden üretilebilir eğitim artefaktı ayrı bir uygulama adayıdır, algoritmik üstünlük kanıtı değildir. Hiçbir ölçüm 12B modelde, gerçek muhasebe/hukuk/diyalog görevlerinde veya eşit kaynak-metni bütçesinde üstünlük göstermedi; nihai tokenizer seçimi ve model kalitesi kararı açık.

## Karşılaştırma bütçesi notu

### İki dilli sohbet metninde token maliyeti

`audit_chat_tokenizers.py` ile 72 özgün sohbet adayının kullanıcı ve asistan metinleri, sohbet şablonu eklenmeden ölçüldü. Altı tokenizer da bu örneklerde giriş metnini bire bir geri çözdü ve bilinmeyen token üretmedi. Özel sohbetler Git'e eklenmedi.

| Tokenizer | Sözlük | Türkçe toplam token | İngilizce toplam token |
|---|---:|---:|---:|
| Su İyesi BPE | 8.000 | 5.781 | 3.858 |
| Ateş İyesi HF Unigram | 8.000 | 6.270 | 4.189 |
| Yer İyesi WordPiece | 8.000 | 5.881 | 3.903 |
| SentencePiece Unigram | 8.000 | 6.328 | 4.227 |
| Qwen3.5-4B Base | 248.066 | 6.296 | 2.516 |
| Mistral NeMo Instruct | 131.072 | 6.721 | 2.538 |

Bu örneklemde Su İyesi, Mistral NeMo'ya göre Türkçede yüzde 14 daha az, İngilizcede yüzde 52 daha çok token kullandı. Dört araştırma tokenizer'ının sözlüğü aynı boyutta. Hazır model tokenizer'larının daha büyük sözlükleri var. Sonuç metin paketleme maliyetini ölçer. Tokenizer değişiminin model kalitesine etkisi için ayrı eğitim gerekir.

#### Su İyesi sözlük boyutu

8.000, 16.000 ve 32.000 BPE adaylarının hepsi aynı 2.825 belgeyle ve aynı byte-level ayarlarla eğitildi. 8.000 adayının yeniden üretilen dosya özeti önceki Su İyesi ile bire bir eşleşti. Aynı 72 sohbetin ham dönüşlerinde ölçüm:

| Sözlük | Türkçe token | İngilizce token | Hatalı geri dönüş / bilinmeyen token |
|---:|---:|---:|---:|
| 8.000 | 5.781 | 3.858 | 0 / 0 |
| 16.000 | 5.298 | 3.400 | 0 / 0 |
| 32.000 | 4.979 | 3.086 | 0 / 0 |

32.000 aday, 8.000'e göre Türkçede yüzde 14 ve İngilizcede yüzde 20 daha az token kullandı. İngilizce toplamı aynı örneklemde Mistral NeMo'dan yüzde 22 yüksek kaldı. Daha büyük sözlük embedding tablosunu da büyütür. Bu nedenle 16.000 ve 32.000 adayları için bir sonraki model kıyasında aynı toplam parametre ve eğitim bütçesi gerekir.

Fit komutu: `python benchmark.py --corpus data/corpus-20261206T094310Z --method bpe --vocab-size 32000 --output data/su-vocab-chat-32000`. Sabit train SHA-256 `c91a7acd491c625b4c41d107af0497276ed47d950a0b61d06b3ae2f8836fc7d2`. Aynı ölçüm için `audit_chat_tokenizers.py` ile üretilen BPE dosyalarını ve özel Natural72 v2 girişini kullanın.

16.000 ve 32.000 adaylarıyla iki tohumda (~11,61 milyon parametre, fark 208), aynı 40 adım ve 10.200 hedef tokenla küçük bir GPT-2 pilotu çalıştı. Toplam parametreyi dengelemek için 16.000 adayının MLP genişliği 3.020, 32.000 adayınınki 1.024 oldu. Her tohumda iki model aynı 285 doğrulama belgesinde ölçüldü. Bunların 282'si Türkçe, yalnız üçü İngilizceydi.

| Tohum | Türkçe 16k bit/bayt | Türkçe 32k bit/bayt | İngilizce 16k bit/bayt | İngilizce 32k bit/bayt |
|---:|---:|---:|---:|---:|
| 42 | 2,8585 | 2,8728 | 4,4110 | 4,1760 |
| 43 | 2,8611 | 2,8924 | 4,4517 | 4,2310 |

Türkçe kayıp iki tohumda da 16.000 adayında biraz daha düşüktü. İngilizce ölçüm üç belgeyle sınırlı. Bu deney aynı token bütçesinde farklı miktarda ham metne ve farklı MLP genişliklerine izin veriyor. Sonuç sohbet kalitesini veya nihai sözlük boyutunu belirlemiyor.

Tekrar: `python tokenizer_lm_pilot.py --corpus data/corpus-20261204T154601Z --fit-corpus data/corpus-20261206T094310Z --bpe-fit data/su-vocab-chat-16000 --bpe-fit data/su-vocab-chat-32000 --output data/yeni-su-lm-42.json --steps 40 --block-tokens 255 --budget-mode fixed_tokens --seed 42 --device cpu`.

**Dengeli haber tanısı.** `prepare_mot_su_diagnostic.py`, hash'i sabit MOT v1.11 arşivlerinden 96 Türkçe ve 96 İngilizce VOA haber kesiti seçti. Tam metin ve kesitleri tokenizer-fit ve model korpuslarında tam eşleşme açısından kontrol etti. Dosyalar ikinci çalıştırmada bayt düzeyinde aynı üretildi. Özel veri çıktısı Git'e eklenmedi. Kesitler yalnızca yukarıdaki iki tohumun değerlendirmesinde `--diagnostic` yoluyla kullanıldı.

| Tohum | Türkçe 16k → 32k bit/bayt | İngilizce 16k → 32k bit/bayt |
|---:|---:|---:|
| 42 | 3,349 → 3,239 | 4,048 → 3,853 |
| 43 | 3,244 → 3,145 | 4,115 → 3,916 |

32.000 aday iki dilde ve iki tohumda daha düşük kayıp verdi. Sonuç tek haber kuruluşu ve iki tohumla sınırlı. 282 belgeli önceki Türkçe doğrulamada sıralama ters kaldığı için iki adayı koruyoruz. Tam eşleşme kontrolü yakın kopyaları dışlamaz. Bu puanlar sohbet kalitesini ölçmez. Tanı dosyasının SHA-256 değeri `2d8a6980935cc201faaa163eda65828b889cbda1d7520a616f1792d2896eb8b9`.

Önceki model pilotları eşit sayıda belge/adım kullandı; tokenizer'lar aynı metinleri farklı sayıda tokene ayırdığı için işlenen eğitim tokenı ve gerçek hesap miktarı eşit değildi. `tokenizer_lm_pilot.py` artık `--budget-mode fixed_tokens` seçeneğiyle her adaya aynı sayıda 1.023-token içerik/paket akışı ve dış BOS bağlamıyla 1.024-token girdi verir. Böylece optimizer adımı, dizi uzunluğu ve hedef tahmin sayısı (adım başına 1.023) eşitlenerek yaklaşık eğitim hesabı karşılaştırılır. BOS ve belge sınırı, tokenizer sözlüğünden bağımsız iki model tokenıdır; `[UNK]` kimliği artık bunlardan biri olarak kullanılmaz. Paket içindeki belge sınırları tahmin hedefine girebilir; raporda içerik tokenları, toplam tahmin sayısı, kaynak belge sayısı ve belge baytları ayrı tutulur. Son belge paket sınırında kesilebildiği için `fixed_tokens` modundaki kaynak bayt sayısı tam tüketilen metin miktarı değildir. Normal belge/bayt koşularında içerik başına BOS ve belge-sonu sınırı eklenir; bu yüzden eğitim örneği en fazla 1.024 model pozisyonudur.

`fixed_bytes` seçeneği aynı ortak belge örneklerini ve ham UTF-8 bayt bütçesini kullanır; optimizer adımı belge sayısına göre eşit kalır, token sayısı ve hesap miktarı tokenizer'a göre değişebilir. Rapor her adayın içerik tokenı, model girdi/hedef tokenı, kaynak baytı, belge ve optimizer adımı sayısını verir. `--device auto` CUDA varsa GPU'yu, yoksa CPU'yu seçer; karşılaştırmalı süre ve bellek sonuçları hedef GPU'da alınmalıdır. Önceki raporları değiştirmez ve yeni sonuçlar gelmeden tokenizer seçimi yapılmamalıdır.

7 Aralık'ta `test_tokenizer_lm_pilot` içindeki 7 birim testi Python 3.14.8, PyTorch 2.14.1, Transformers 5.17.0 ve Tokenizers 0.23.2 ile CPU üzerinde geçti. Bu, seçim/paketleme ve kayıp ölçümü yardımcılarını denetler; CUDA koşusunu, eşit-bütçe tokenizer kalitesini veya model başarımını doğrulamaz.

Yeni, boş bir rapor dosyasıyla örnek koşu:

```sh
python tokenizer_lm_pilot.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --fit-corpus data/tokenizerin-egitildigi-korpus --tokenizers data/tokenizer-deneyi --output reports/fixed-budget-yeni.json --steps 100 --budget-mode fixed_tokens --seed 42
```

Ham metin maruziyeti kontrolü için, ortak train bölümünün büyüklüğüne uygun bir bayt hedefi seçerek:

```sh
python tokenizer_lm_pilot.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --fit-corpus data/tokenizerin-egitildigi-korpus --tokenizers data/tokenizer-deneyi --output reports/fixed-bytes-yeni.json --budget-mode fixed_bytes --target-bytes 100000 --seed 42
```

Belge bütünlüğünü korumak için seçilen toplam bayt hedefin altında kalabilir; gerçek toplam raporda yazılır. `fixed_bytes` eşit hesap deneyi değildir, `fixed_tokens` da her adayın aynı ham metni gördüğü anlamına gelmez. İki koşulu yan yana raporlayıp verimlilik ile kaliteyi ayrı yorumla.

`--fit-corpus`, aday tokenizer'ların eğitim/validasyon bölümlerini doğrular, tokenizer dosyalarını eğitim raporundaki SHA-256 değerleriyle eşleştirir ve tokenizer'ı seçerken görülen metinleri model pilotu validasyonundan çıkarır. Bu yalnızca birebir normalleştirilmiş metin tekrarlarını yakalar; yakın kopya ve aynı kaynaktan türeyen metinler ayrıca denetlenmelidir.

`--device cpu` ile kod yolu ve küçük ölçekli eğitim karşılaştırması GPU'suz da çalıştırılabilir; CPU süreleri GPU performansına taşınamaz. Eşit token bütçesi eşit parametre sayılı mimaride yaklaşık hesap eşitliği sağlar; veri çeşitliliği/kalitesi veya gerçek 12B kalite eşitliği sağlamaz. Gerçek Türkçe görevleri ve bağımsız test kümesi hâlâ gerekir.

### Sızıntı kontrollü CPU model pilotu — 7 Aralık 2026

Yeni pilot, `corpus-20261204T154601Z` model korpusunu ve `corpus-20261206T094310Z` tokenizer-fit korpusunu resmi doğrulayıcıdan geçirdi. Aday dosyaları, `tokenizer-repro-20261207/sonuclar.json` içindeki eğitim verisi ve SHA-256 değerleriyle eşleşti. Model validasyonundan tokenizer eğitim/validasyon metinleriyle birebir normalize edilmiş 69 kayıt çıkarıldı; tokenizer roundtrip'i veya uzunluk sınırını geçemeyen 27 kayıt daha dışarıda kaldı. Böylece aynı 280 geçerli kayıt her üç modelde puanlandı. Model train bölümünün 267 kaydı tokenizer eğitim metniyle çakışıyor; tokenizer-fit validation ile model train/test ve filtrelenmiş model validation arasında birebir çakışma yok. Yakın kopya ve türetilmiş kaynak örtüşmesi bu hash kontrolüyle yakalanmaz.

Her aday aynı 100 adımı, 1.024 pozisyonu, 5.470.208 parametreli GPT-2 pilot mimarisini ve 102.300 tahmin-tokenı bütçesini kullandı. Tek tohum (`42`), CPU (`PyTorch 2.14.1`, `Transformers 5.17.0`, `Tokenizers 0.23.2`) kullanıldı. Kaynak grup içindeki negatif log olasılıkları UTF-8 baytına göre ağırlıklandırıldığında:

| Aday | Türkçe BPB | İngilizce BPB | Üç eğitim koşusu, CPU saniye |
|---|---:|---:|---:|
| BPE | 2,516 | 4,683 | 100,5 |
| WordPiece | 2,546 | 4,801 | 100,8 |
| Unigram | 2,834 | 4,629 | 101,6 |

Makinece okunabilir ayrıntı [CPU pilot raporunda](reports/tokenizer-lm-pilot-cpu-20261207.json) kayıtlıdır. Aynı koşuyu yeni bir çıktı adına yazarak yinelemek için depo kökünden:

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.torch ps.transformers ps.tokenizers ])' --command python tokenizer_lm_pilot.py --corpus data/corpus-20261204T154601Z --fit-corpus data/corpus-20261206T094310Z --tokenizers data/tokenizer-repro-20261207 --output reports/tokenizer-lm-pilot-cpu-reproduction.json --steps 100 --budget-mode fixed_tokens --seed 42 --device cpu
```

Bu yalnızca 100 adımlı, tek tohumlu altyapı/ön sinyaldir; validasyonun çoğu sentetik Türkçe içerikten gelir, İngilizce bölümde 3 belge vardır ve GPU süresi ölçülmemiştir. BPE burada Türkçe BPB bakımından önde çıktı diye tokenizer seçilmedi; test bölümü korunuyor.

### `wiki50` korpusunda dört adaylı sabit-token karşılaştırması — 7 Aralık 2026

100 adım ve tokenizer başına 102.300 tahmin tokenı eşitlenerek 5.470.208 parametreli aynı GPT-2, 42/43/44 tohumlarıyla CPU'da eğitildi. Sabit üç tokenizer dosyasına doğrulanmış SentencePiece Unigram eklendi. Önceki fit metniyle birebir tekrar nedeniyle 232 model-doğrulama örneğinin 229'u çıkarıldı; kalan üç sentetik örnek kalite ölçümü için yetersizdir. Bu nedenle aşağıdaki tablo yalnızca daha önce incelenmiş 485 Wikisource parçasındaki tanıyı gösterir:

| Aday | Bit / UTF-8 bayt, ortalama ± popülasyon SD |
|---|---:|
| BPE | 3,962 ± 0,010 |
| WordPiece | 4,048 ± 0,007 |
| HF Unigram | 3,988 ± 0,023 |
| SentencePiece Unigram | 3,942 ± 0,005 |

SentencePiece Unigram bu sınırlı örnekte BPE'den yaklaşık 0,020 bit/bayt düşük çıktı; bu fark tokenizer seçmeye yetmez. Üç tohum güven aralığı değildir; Wikisource nihai bağımsız test değildir ve tokenizer yöntemleri farklı metin ön işleme yollarıyla eğitilmiştir. Eşit token bütçesine rağmen ham eğitim baytları adaylar arasında farklıydı. Sonuçları ve tam hash/provenance kayıtlarını [toplu raporda](reports/tokenizer-lm-pilot-wiki50-fourway-multiseed-20261207.json) ve her bir [42](reports/tokenizer-lm-pilot-wiki50-fourway-seed42-20261207.json), [43](reports/tokenizer-lm-pilot-wiki50-fourway-seed43-20261207.json), [44](reports/tokenizer-lm-pilot-wiki50-fourway-seed44-20261207.json) koşusunda bul.

Özet testleri; adayların ve tanı gruplarının eşleşmesini, belge/bayt sayılarının aynı olmasını ve raporların doğru üç farklı tohumdan gelmesini doğrular. Nihai karar için bağımsız, daha çeşitli ve hak/mahremiyet incelemesi yapılmış veri ile Türkçe görev ve biçimbilim testleri gerekir.

## Yayınlanabilir karşılaştırma için sonraki karar kapısı

Bu ön sonuçlardan tokenizer seçilmemeli. Yeni kıyas, önceki test/diagnostic kayıtlarından belge düzeyinde ayrı, kaynağı ve sürümü sabit bir Türkçe-İngilizce test kümesi kullanmalı. Ön işleme, normalizasyon, sözlük boyutu ve eğitim metni bütün adaylarda aynı tutulmalı; yalnızca tokenizer yöntemi değiştirilmelidir.

- **Verimlilik:** Dil ve kaynak türüne göre UTF-8 bayt/token, karakter/token, kelime başına parçalanma, p50/p95 token uzunluğu, bilinmeyen token ve encode/decode kayıpsızlığını raporla.
- **Dil modeli:** Aynı küçük mimari ve eşit eğitim tokenı bütçesinde birden fazla tohumla eğit; aynı ayrılmış metinde token kaybının yanında BPB ve eğitim süresi/tepe VRAM'i raporla. Eşit token bütçesi aynı miktar ham metin görülmesini sağlamaz; `train_documents_consumed` bu farkı görünür kılar.
- **Kaynak maruziyeti kontrolü:** İkinci, açıkça ayrı tabloda her adaya aynı ham metin baytlarını ver. Bu koşul token ve hesap miktarını eşitlemez; BPB, süre ve bellekle birlikte “aynı kaynak metninde ne öğrendi?” sorusunu yanıtlar.
- **Türkçe görevler:** Dil modeli kaybından ayrı, önceden yazılmış ve saklı testlerde ek/iyelik/hâl çözümleme, çekimli biçimi tanıma, yazım varyantı ve iki dilli komutları ölç. Görev cevap anahtarı test koşusundan önce sabitlenmeli.

### Biçimbilim değerlendirme adayları

Türkçenin eklemeli yapısını ölçmek için elle etiketlenmiş kaynaklar, genel metin kaybının yanında ayrı bir değerlendirme katmanı sağlar:

- [Turkish Web Treebank (TWT)](https://github.com/google-research-datasets/turkish-treebanks): 4.851 cümlede bölümleme ve biçimbilim etiketleri; depo Apache-2.0 bildiriyor. Resmî okuyucunun kuralı sıra indeksi mod 10 için 0–7 train, 8 dev, 9 test. Kaynağın Wikipedia ve web bölümleri ayrı raporlanmalı.
- [UD Turkish BOUN](https://universaldependencies.org/treebanks/tr_boun/index.html): 9.761 elle etiketlenmiş cümle; lemma ve biçimbilim özellikleri insan tarafından düzeltilmiş. Lisans CC BY-SA 4.0; atıf ve aynı lisans koşulları, olası yeniden dağıtım öncesinde ele alınmalı.
- [SIGMORPHON 2024 Inflection Shared Task](https://github.com/sigmorphon/2024InflectionST): 380 Türkçe fiil lemması ve ortalama 211,2 biçimli paradigma ile çekim biçimi üretme/tanıma için dar kapsamlı ek sınaması. Genel Türkçe başarımını temsil etmez; veri lisansı ve görev bölmeleri kullanılmadan önce ayrıca doğrulanmalı.

### TWT biçimbirim sınırı ön ölçümü — 7 Aralık 2026

TWT `web` ve `wiki` bölümleri sabit `40838e5cbe3f2882d4e768a3d782e6219e50b52a` revizyonundan indirildi ve SHA-256 ile kaydedildi. Resmî sıra kuralı her dosyada ayrı uygulandı: cümle sıra numarası mod 10 için 0–7 train, 8 dev, 9 test. Test bölümü tokenizer puanlamasına katılmadı. Tek bir tokenizer token sınırı ile gold çekim grubu sınırının tam aynı Unicode konumunda olup olmadığı sayıldı. Token sayıları sadece en az bir iç çekim sınırı olan yüzey kelimelerinden gelir. Split lemma düzeyinde gruplanmadı; aynı lemma train ve dev'de bulunabilir. Rapor: [twt-morphology-20261207.json](reports/twt-morphology-20261207.json); tekrar çalıştırma için README'deki Nix shell komutunu `twt_morphology_probe.py` ile kullan.

| Aday | Web dev: morfem sınırı recall / tokenizer sınırı precision | Wiki dev: recall / precision | Roundtrip hatası (dev) |
|---|---:|---:|---:|
| BPE | 0,7538 / 0,3741 | 0,7473 / 0,3659 | 0 |
| WordPiece | 0,7064 / 0,3050 | 0,6915 / 0,3007 | 0 |
| Unigram | 0,8052 / 0,3566 | 0,7815 / 0,3511 | 0 |

Bu ölçümde Unigram daha çok gold sınırını yakalıyor; BPE'nin tokenizer sınırları daha seçici. Morfolojik olarak parçalanmış kelime alt kümesinde Unigram daha çok token üretiyor. Yalnızca bu proxy ile tokenizer seçilmez: tekrar eden kelime biçimleri sonuçları ağırlıklandırır, TWT web/wiki alanları sınırlıdır, morfem uyumu LLM kalitesi değildir ve sonuçlar model eğitim bütçesiyle kontrol edilmedi. Test bölümü korunuyor; daha geniş bağımsız benchmarklar ve eşit bütçeli model deneyleri açık.

### Lemma görülmemiş doğrulama altkümesi

Resmî `dev` bölümü ayrıca şu kısıtla raporlanır: yüzey biçiminin lemma'sı hem `web` hem `wiki` resmî eğitim cümlelerinin tamamında görülmemiş olmalı. Tokenizer'lar TWT üzerinde eğitilmedi; bu altküme yalnızca tekrar eden lemma'ların morfoloji önölçümüne etkisini görmeye yarayan küçük bir tanıdır. Her yöntemde 36 web ve 90 wiki biçimbilimli kelime örneği kaldı. Web'de recall/precision BPE 0,7442/0,2857, WordPiece 0,7907/0,2720, Unigram 0,8372/0,2975; wiki'de sırasıyla 0,8099/0,2685, 0,8264/0,2591 ve 0,8843/0,2751. Unigram'ın recall üstünlüğü bu küçük dilimlerde de görüldü; örnek sayısı genel sonuç çıkarmak için yetersiz. Tam sayımlar [aynı rapordadır](reports/twt-morphology-20261207.json).

### Sabit lemma gruplu ek tanı — 7 Aralık 2026

Önceki “görülmemiş lemma” altkümesinin küçük kalması üzerine resmi TWT test cümleleri yine tamamen dışarıda tutularak, yalnızca resmi train+dev cümlelerindeki biçimbilimli kelimeler için ayrı bir tanı üretildi. Lemma'lar SHA-256(UTF-8 lemma) ilk 8 bayt mod 5 kuralıyla bir kez ve kaynağa bakmadan holdout/reference gruplarına atandı; her lemma bütün örneklerinde aynı grupta kaldı. Web'de 280/1.426, wiki'de 465/2.159 lemma holdout'a düştü. Tutulan lemma kümelerinin iki kaynakta ve üç tokenizer'da birebir aynı olduğu doğrulandı. Sonuçlar [ayrı makinece okunur raporda](reports/twt-morphology-lemma-group-20261207.json); 2.000 tekrar bootstrap lemma kümelerini eşleştirerek örnekledi.

Holdout'taki web/wiki morfem sınırı recall ve token-boundary precision sırasıyla BPE 0,7314/0,3366 ve 0,7428/0,3304; WordPiece 0,7536/0,3074 ve 0,7479/0,2957; Unigram 0,8026/0,3375 ve 0,7711/0,3227 oldu. Unigram-BPE recall farkı web'de +0,0712 (95% bootstrap aralığı +0,0138 ila +0,1396), wiki'de +0,0283 (-0,0242 ila +0,0785); wiki aralığı sıfırı içeriyor. Bu oranlar kelime örnekleri üzerinden havuzlanır, belirsizlik lemma kümeleriyle hesaplanır. TWT tek korpus/sürümüdür; bu tanı morfem sınırı proxy'si dışında kalite veya aşağı-akış başarı kanıtı değildir ve tokenizer seçimini sonuçlandırmaz.

### Resmî TWT test bölümünün tek seferlik değerlendirmesi — 7 Aralık 2026

Dev ve lemma gruplu ölçümler kaydedildikten sonra, üç sabit tokenizer aynı resmi TWT test cümlelerinde karşılaştırıldı. [Test raporu](reports/twt-morphology-official-test-20261207.json) kaynak dosyası/tokenizer karmalarını, annotation-text yeniden kurma kontrollerini ve 2.000 tekrar eşleştirilmiş cümle bootstrap'ını içerir. Web/wiki recall ve precision: BPE 0,7894/0,3804 ve 0,7706/0,3759; WordPiece 0,7202/0,3009 ve 0,7176/0,3066; Unigram 0,8138/0,3556 ve 0,8008/0,3516. Unigram-BPE recall farkı web'de +0,0244 (95% aralık -0,0055 ila +0,0564; sıfırı kapsar), wiki'de +0,0302 (+0,0094 ila +0,0532); precision farkı web'de -0,0248, wiki'de -0,0243 ve iki aralık da sıfırın altındadır. WordPiece her iki kaynakta recall ve precision bakımından BPE'nin altında kaldı. Test cümleleri train+dev'den ayrı olsa da lemma'ların çoğu train'de görülmüştü; rapor test lemma örtüşmesini sayar ve lemma-gruplu holdout'u ayrıca verir. Test bölümü artık gözlemlendi; bu sonuçlar TWT ölçütü için son rapordur ve bu bölüm tokenizer ayarlamak/seçmek için tekrar kullanılmamalıdır. Tek veri sürümündeki sınır uyumu, gerçek metin üretimi veya model başarımı değildir; kalıcı tokenizer seçimi için görev ve eşit bütçeli dil modeli sonuçları hâlâ gerekir.

Bu kaynakları ilk aşamada eğitim dışında tut. Test cümlelerini veya biçimlerini eğitim korpusuna, tokenizer öğrenme metnine ya da prompt örneklerine katma; mümkünse aynı lemma/paradigmanın biçimlerini bölümler arasında ayır. Tokenizer için altın biçimbirim sınırlarında parçalanma, biçim başına token sayısı ve geri dönüş kaybını; model için lemma+özellikten doğru biçim üretme ve etiket çözümleme doğruluğunu ayrı raporla. Kaynak lisansı, önerilen split ve içerik özetleri deneyden önce kaydedilmeli; bu kaynaklar henüz eğitim veya yeniden dağıtım için onaylanmış değildir.

### Bağımsız UD Turkish-BOUN test kaynağı — 7 Aralık 2026

[UD Turkish-BOUN](https://universaldependencies.org/treebanks/tr_boun/index.html) test split'i, resmi [UniversalDependencies deposu](https://github.com/UniversalDependencies/UD_Turkish-BOUN/tree/09521f40c90904df85524b8e0b43afba6e4c7823) `09521f40c90904df85524b8e0b43afba6e4c7823` commit'inden ölçüldü. Treebank CC BY-SA 4.0 lisansı bildirir; ham CoNLL-U dosyası yerel, git dışı önbellekte kaldı ve rapor yalnızca toplu sayı içerir. Test 979 cümlede 12.015 görünür sözcükten oluştu; 194 CoNLL-U multiword-token satırı tek yazılış olarak değerlendirildi, bileşenlerin UD özellik adları yalnızca karmaşıklık kovası için birleştirildi. Bu UD özellikleri altın morfem sınırı değildir.

| Tokenizer | Token/UTF-8 bayt | Token/yazılı sözcük | Birden çok tokena bölünen sözcük | Decode hatası |
|---|---:|---:|---:|---:|
| BPE | 0,4011 | 2,451 | %70,24 | 0 |
| WordPiece | 0,4542 | 2,776 | %78,23 | 0 |
| Unigram | 0,4316 | 2,638 | %70,91 | 0 |

2.000 tekrarlı eşleştirilmiş cümle bootstrap'ında BPE'ye göre token/UTF-8 bayt farkı WordPiece için +0,0532 (95% aralık +0,0513 ila +0,0550), Unigram için +0,0306 (+0,0287 ila +0,0326) çıktı. Unigram'ın bölünmüş-sözcük oranı farkı +0,0067 (+0,0030 ila +0,0102), WordPiece'in farkı +0,0799 (+0,0746 ila +0,0852) idi. Bu, TWT dışındaki tek bir Türkçe haber/kurgu dışı test kaynağında sıkıştırma ve sözcük bölünmesi tanısıdır; TWT biçimbilim sınırı sonuçlarıyla farklı ölçüyü paylaşmaz, genel dil başarısı veya tokenizer seçimi kanıtı değildir. [Tam rapor](reports/ud-turkish-boun-tokenizer-20261207.json); kaynakla tekrarlama aracı [ud_boun_tokenizer_probe.py](ud_boun_tokenizer_probe.py).

Bu test bölümünü, 9 split'i de doğrulanan üç yerel pilot korpusla ayrıca karşılaştırdım ([örtüşme denetimi](reports/ud-turkish-boun-overlap-20261207.json)). 979 cümlenin 471'inde en az beş ayrı beş-kelime dizisi vardı; bu altkümede hiçbir corpus split'iyle birebir normalize metin eşleşmesi veya %80+ BOUN-cümlesi 5-gram kapsaması görülmedi. En yüksek kapsama %12,5'ti. Kısa cümleler ve beş-kelime filtresinin kapsamadığı yakın kopyalar bu sonucu etkileyebilir; bu yalnızca karşılaştırılan üç yerel korpusa karşı sınırlı bir sızıntı kontrolüdür, paraphrase'i veya başka veri kaynaklarını dışlamaz.

Model seçimi yalnızca bu ölçümlerin birlikte yorumlanmasıyla yapılmalı. Bu deneyler kendi tokenizer'ıyla sıfırdan küçük dil modeli kıyasını destekler; hazır bir QLoRA temel modelinde tokenizer değiştirilmesini kanıtlamaz. Bunun için [temel model/tokenizer aktarım planı](EGITIM-STRATEJISI.md#tokenizer-ile-temel-model-uyumu) ayrı tutulur.

- Veri: `corpus-20261204T154713Z`, 2.677 eğitim, 404 test kaydı; özellikler ve uyarılar [CORPUS-RAPOR.md](CORPUS-RAPOR.md) içinde.
- Platform: Ubuntu WSL2, Python 3.14.4, Hugging Face tokenizers 0.23.2; eğitim CPU üzerinde gerçekleşti. RTX 4060 8 GB görüldü ama tokenizer eğitimi GPU kullanmadı.
- Her aday aynı eğitim ve test verisi, byte-level ön işleme ve 8.000 üst sözlük sınırını kullandı. Yönteme özgü diğer varsayılanlar farklı olabilir.

| Yöntem | Türkçe token / UTF-8 bayt | İngilizce token / UTF-8 bayt | Geri dönüş hatası (TR / EN) | Bilinmeyen token (TR / EN) |
|---|---:|---:|---:|---:|
| BPE | 0,2740 | 0,3273 | 0 / 0 | 0 / 0 |
| WordPiece | 0,2767 | 0,3297 | 1 / 0 | 1 / 0 |
| Unigram | 0,3282 | 0,3458 | 0 / 0 | 0 / 0 |

WordPiece'in byte-level işaretlerini çözen kod düzeltildikten sonra tek Türkçe kayıtta `[UNK]` ve buna bağlı geri dönüş hatası kaldı. Bu, o örneği bu düzenekle kayıpsız temsil edemediğini gösterir; tek başına mimarinin bütün uygulamalarına genellenemez.

Kaynak metinlerinin ilk sayfaları ve belge başına ilk 512 karakteri kullanıldı; İngilizce testte yalnızca 68 kayıt var. Sentetik veriler ve ansiklopedi metinleri doğal dilin tamamını temsil etmiyor. Token/bayt düşük olması tek başına daha iyi dil modeli demek değildir. Kalıcı tokenizer seçimi için daha geniş veriye, ayrı çok çeşitli testlere ve eşit bütçeli model deneylerine ihtiyaç var. Kaynak izinleri ve dış benchmark örtüşmesi henüz tamamıyla doğrulanmadı.
