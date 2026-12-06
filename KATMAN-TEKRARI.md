# Katman tekrarını araştırma notu

## Önceki çalışmalar

Üç katmanı üç kez uygulama fikri özgün bir keşif değildir. [Universal Transformers](https://arxiv.org/abs/1807.03819) tekrarlanan dönüşüm ve durdurma mekanizmasını, [ALBERT](https://arxiv.org/abs/1909.11942) katmanlar arası ağırlık paylaşımını inceledi. Daha yakın [latent thoughts çalışması](https://arxiv.org/abs/2502.17416) döngü sayısı ile derinlik arasında görev bağımlı sonuçlar raporluyor. [MobileLLM](https://arxiv.org/abs/2402.14905), [Mixture-of-Depths](https://arxiv.org/abs/2404.02258) ve [LayerSkip](https://arxiv.org/abs/2404.16710) düşük bellek veya değişken hesap bütçesine farklı yollar gösteriyor.

2026 tarihli [Gated Recurrent Transformers (GRT)](https://arxiv.org/abs/2608.15062), sabit ön katmanlardan sonra bir veya birkaç çekirdek bloğu kapı, gürültü ve başlangıç temsiline koşullu projeksiyonla yineliyor; eğitimde yineleme derinliğini örnekleyerek erken çıkışları da öğretiyor. Makalenin yayımladığı [resmî uygulama](https://github.com/Amr-Hegazy1/gated-recurrent-transformer) nanoGPT tabanlıdır. En küçük eşit-FLOP kıyasında 1+1×10+1 düzeni 12 katmanlı GPT-2 Small ile karşılaştırılmış; en büyük dil modeli koşuları 1024 bağlam uzunluğunda ve yaklaşık 9,8B eğitim tokenında yapılmış. Sonuçlar bu küçük Umay pilotunun veya 128k bağlamın kanıtı değildir. Bu çalışmalar Umay'da kazanım olacağını kanıtlamaz.

## 4060 üzerinde ilk kontrollü pilot

`depth_sharing_pilot.py`, aynı 8.000 öğeli deney BPE dosyasıyla GPT-2 biçiminde üç yapı kurar: 3 ayrı blok/3 uygulama, 3 ayrı blok/9 uygulama, 9 ayrı blok/9 uygulama. Tekrarlı yapıda aynı üç modülün nesneleri tekrar kullanılır; böylece paylaşım gerçek ağırlık paylaşımıdır. Üç rastgele tohumda (42–44), yapı başına aynı sıradaki 500 eğitim belgesi, 500 adım ve aynı doğrulama/tanı metinleri kullanıldı. Eğitimde işlenen içerik tokenları aynıydı. Farklı derinliğin işlem süresi ve FLOP'u aynı değildir. Küçük modeller yalnızca mimariyi elemek içindir; hedeflenen 9–12B modelin ölçek deneyi değildir.

| Yapı | Parametre | 500 adım ort. saniye | Türkçe ansiklopedi bit/bayt | Türkçe Wikisource bit/bayt |
|---|---:|---:|---:|---:|
| 3 blok, 3 uygulama | 4.679.936 | 4,98 | 3,046 | 3,987 |
| 3 blok, 9 uygulama | 4.679.936 | 10,79 | 3,132 | 4,052 |
| 9 blok, 9 uygulama | 9.418.496 | 11,52 | 3,115 | 4,048 |

Düşük bit/bayt daha iyi. Üç tohumun tümünde kısa yapı, hem paylaşımlı hem ayrı dokuz uygulamalı yapıdan daha düşük kayıp verdi. Paylaşımlı dokuz uygulama, dokuz ayrı bloktan da iyi değildi. Bu kısa eğitim, daha derin yapıların yeterince öğrenmeden ölçülmüş olabileceği anlamına gelir; gerçek muhakeme veya belge çıkarımı testi değildir. Wikisource tanısı daha önce görüldüğü için bağımsız nihai test sayılmaz. Korpus büyük ölçüde sentetiktir. Aynı adım sayısı eşit duvar saati veya hesap maliyeti değildir. 9 katmanlı modelin üretim çıkarımı için önbellek ve hız deneyi yapılmadı. **Bu sonuçla katman tekrarını Umay'a seçmiyoruz.**

Yeniden çalıştırma için doğrulanmış korpus, sabit tokenizer ve Wikisource tanısı GPU makinesinde bulunmalıdır. Örnek:

```sh
~/mistizik/ml-env/bin/python depth_sharing_pilot.py --corpus data/corpus-20261206T192736Z --tokenizer data/tokenizer-wiki50-j07-20261206/bpe.json --diagnostic data/wikisource-diagnostic-20261206T194251Z --mode shared3x3 --seed 42 --steps 500 --output data/depth-pilot-new.json
```

Dokuz [sayısal koşu raporu](reports/README.md) korpus, tokenizer ve kod özetlerini, kaynak türlerine göre sonuçları, süreyi ve süreç içi tepe GPU belleğini içerir; ham metin içermez.

## Araştırılabilecek hipotez

Belge alanı çıkarımında kaynak kanıtı zayıfsa veya bağımsız sayı/şema kontrolü uyuşmazlık bulursa, aynı belge için daha fazla hesap ayıran bir sistem araştırılabilir. Sabit hesap bütçesinde bunun gerçekten faydalı olup olmadığı, farklı modellerin belirsizlik ve kaynak kanıtı kalibrasyonu ile insan tarafından etiketlenmiş belgelerde ölçülmeli. Dinamik derinlik ve dış doğrulama üzerine önceki çalışmalar bulunduğundan **bu özgün bir teknik iddiası değildir**. Yeni teknik, blog veya sosyal paylaşım için önce açık tanım, önceki çalışmalardan ayrım, eşit bütçeli bağımsız deney ve tekrarlanabilir sonuç gerekir.
