# Mistizik — Umay ve İye araştırması

## Umay 1.0 durumu

İlk Türkçe ve İngilizce sohbet sürümü geliştirme aşamasında. Fiziksel RTX 4060'ta dört eğitim adımı tamamlayan 4B adaptör, ayrı stok kartı geliştirme setinde tabanın 21/48 sonucunu 24/48'e çıkardı. Ölçüm, stok kartı görevlerinde sıkı eşleşmeye dayanıyor. Genel sohbet karşılaştırması henüz tamamlanmadı. [GPU deney kaydı](GPU-ORTAMI.md#özel-stok-kartı-pilotu-ve-geliştirme-kıyası-9-aralık-2026).

`prepare_natural72_pilot.py`, 72 özgün sohbet adayından özel inceleme için 24 eğitim ve 8 izleme örneği ayırır. Sabit 4B Qwen tokenizer'ıyla seçilen tam konuşmalar 61–342 token, yani 384 token taslak sınırına sığıyor. CUDA bellek kullanımı ve veri incelemesi açık. Ayrı geliştirme setindeki 24 sohbet ve 56 ölçüt için `umay_natural_dev.py`, taban ve adaptör çıktılarını model adlarını gizleyerek insan değerlendirmesine hazırlar. Değerlendirici `review.json` üzerinden `ratings-template.json` kopyasına her ölçüt için 0 veya 1 girer. Cevap anahtarını ayrı tutun ve değerlendirme bittiğinde `--packet-dir` ile `--ratings` seçeneklerini kullanarak dil ve beceri sonuçlarını hesaplayın.

## Araştırma özeti

Güncel veri kümesi ve eğitim hazırlık kararı: [VERI-HAZIRLIK.md](VERI-HAZIRLIK.md). MOT v1.11'in Türkçe/İngilizce haber alt kümeleri ilk kez indirildi ve tarandı; tek kaynaklı olduğu ve hak/mahremiyet incelemesi beklediği için eğitim korpusu olarak onaylanmadı.

Umay 1.0 Türkçe ağırlıklı iki dilli ilk model hedefidir. Su İyesi (BPE), Ateş İyesi (Unigram) ve Yer İyesi (WordPiece) tokenizer adaylarının çalışma adlarıdır. Tokenizer/veri envanteri deneylerine ek olarak Qwen3-0.6B yapılandırılmış-belge SFT, 12B Mistral-Nemo tabanlı kısa QLoRA ve 4B sentetik sohbet SFT pilotları yürütüldü. Genel sohbet kalite kapısı henüz doğrulanmadı; önceki 0.6B sohbet testinde adaptör temel modelden düşük kaldı. Bu küçük adaptör pilotları yayıma hazır veya bağımsız Umay değildir; 4B koşusu yalnızca 32+32 sentetik diyalog ve dört optimizer adımını kapsar. Sonuçlar [model değerlendirme planı](MODEL-EVALUASYON-PLANI.md) ve [deney günlüğünde](reports/README.md) kayıtlıdır. Ön tokenizer sonuçları [TOKENIZER-PILOT.md](TOKENIZER-PILOT.md) dosyasındadır.

## Uzun vadeli hedef

Mistizik; Türkçe belgeleri anlayan, masa başı ve muhasebe işlerinde insan denetimiyle çalışan kaynak kodu erişilebilir araçlar ve modeller geliştirmeyi hedefler. Belge verileri yerel kalır. İlk sohbet edilebilir Umay için 9–12B parametre hedefleniyor; [GPU sınırı](GPU-ORTAMI.md) ve [katman tekrarı araştırması](KATMAN-TEKRARI.md) bu kararın henüz doğrulanmadığını açıklıyor. Fatrocu ile entegrasyon araştırılacaktır. Umay 1.0 henüz eğitilmemiştir: deneysel LoRA/QLoRA adaptörleri bu hedef modeli, kendi tokenizer'ını veya gerçek muhasebe performansını doğrulamaz.

## Bu deponun kapsamı

`umay-research`, veri kökeni, tokenizer karşılaştırması ve model değerlendirmesi için araştırma kaydıdır; sohbet/çalıştırma kodu ayrı [umay](https://github.com/mistizik/umay) deposundadır. Özel eğitim verisi, adapter ve temel model ağırlıkları Git'e konmaz. Tokenizer uygulamaları kendi deposuna ayrılana kadar bu depodaki deney kodu kaynak kabul edilir. `AGENTS.md`, raporları ve proje notlarını gerektikçe açma kuralını içerir.

Veriyi yerelde parça parça hazırlayıp kalıcı kopyaları Drive'da saklama akışı [VERI-DEPOLAMA.md](VERI-DEPOLAMA.md) dosyasındadır. Büyük kaynakların tamamı depoya veya çalışma makinesine sığmıyorsa yeniden üretilebilir shard işleme kullanılır.

## Çalıştırma

```sh
python collect.py inventory
python collect.py pilot
python triage.py
python audit_cards.py
# Yerelde mevcut kart envanterini güncel etiket sinyalleriyle yeniden sınıflandırın:
python refine_inventory.py data/kart-denetimi-ESKI.jsonl --output data/kart-denetimi-YENI.jsonl --summary data/kart-ozeti-YENI.json
# Beyan edilmiş depo kaynaklarını gruplandırın ve yönlü benchmark sinyallerini incelemeye alın:
python source_lineage.py data/kart-denetimi-YENI.jsonl --output data/kaynak-iliskileri-YENI.jsonl --summary data/kaynak-iliskileri-YENI.json
python refine_inventory.py data/kart-denetimi-YENI.jsonl --lineage data/kaynak-iliskileri-YENI.jsonl --lineage-summary data/kaynak-iliskileri-YENI.json --output data/kart-denetimi-SONRAKI.jsonl --summary data/kart-ozeti-SONRAKI.json
python inspect_candidates.py data/kart-denetimi-TARIH.jsonl --limit 40
python sample_sources.py
python corpus.py --pages 4
python verify_corpus.py data/corpus-YYYYMMDDTHHMMSSZ
# Tokenizer eğitimini RTX 4060 bilgisayarında çalıştırın:
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python3.withPackages (ps: [ ps.tokenizers ])' --command python benchmark.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --output data/tokenizer-deneyi-1
```

Envanter Hugging Face `language:tr` filtresini sayfalar; kartların doğruluğunu veya gerçek lisans uygunluğunu garanti etmez. Pilot Wikimedia Wikipedia'nın 20231101 Türkçe ve İngilizce train bölümlerinin ilk 500'er satırıdır. Satır numarası ve kaynak URL'si tutulur; Hugging Face dönüştürülmüş görüntüleyici verisinin kaynak sürümü sabitlenmemiştir. Ham veri ve üretilen tokenizerlar paylaşılmadan önce kaynak şartları ve kişisel veri gözden geçirilmelidir.

Kaynak önizlemesi açıkça `tr` veya `tur_Latn` olarak adlandırılan train konfigürasyonunu tercih eder; yoksa ilk train konfigürasyonunu seçer ve dilini doğrulanmamış olarak işaretler. Güncel sonuçlar `data/icerik-onizleme-v3.jsonl` dosyasına yazılır; önceki taramalar ayrı tutulur. Her yeni kayıtta girdi kart envanterinin SHA-256 özeti ve önizleme öncesi/sonrası gözlemlenen Hub depo SHA'ları kaydedilir; arada değişen kaynak reddedilir. Viewer satırları bu SHA'ya sabitlenmiş değildir. Aynı envanterle yeniden çalıştırmada başarılı kayıtlar korunur, hatalı kayıtlar tekrar denenir; değişmiş envanter yeni sonuç olarak taranır. İlk 10 satırın şeması ve basit örüntü sayıları saklanır, metinler kaydedilmez; bu işlem kaynak onayı, dil tespiti veya temsili örnekleme değildir.

Önizleme iki çalışanla sınırlıdır; geçici ağ/sunucu sorunlarını sınırlı sayıda yeniden dener. HTTP 429 hız sınırında kuyruğu durdurur ve 2 çıkış koduyla tamamlanmamış durumu bildirir; zaten başlamış bir istek tamamlanabilir. Hata kaydında gözlem zamanı ve varsa `Retry-After` değeri bulunur; sağlayıcının bekleme süresi dolmadan yeniden başlatmayın. Varsayılan tekrar çalıştırma önceki hataları yeniden dener; `--skip-errors` denenmiş hataları atlayıp hiç denenmemiş adaylara odaklanır. Aynı çıktı dosyasına eşzamanlı iki tarama başlatmayın. Kaydedilen lisans etiketleri tarama anındaki yeni bir lisans doğrulaması değil, girdi envanterindeki eski beyanlardır. `summarize_previews.py` son denemeleri, ham metin veya kaynak kimliği yayımlamadan özetler.

Deney seçilen corpus klasöründeki train ve varsayılan olarak validation bölümleriyle 8000 sözlük sınırında byte-level BPE, WordPiece ve Unigram'ı karşılaştırır. Veri doküman kimliğine göre eğitim/teste ayrılır. Token/byte, bilinmeyen token ve metin geri dönüşü ölçülür; süreler yalnızca aynı makinedeki kaba ölçümlerdir. Gerçek sözlük boyutları ve dekoder davranışı farklı olabilir. Bilinmeyen tokenı veya geri dönüş hatası olan yöntemler güvenilir sayılmamalı.

WordPiece yapılandırması byte-level devam sembollerini sözlük sınırı içinde saklar; tek ön-token 4.096 byte-level sembolü aşarsa yine bilinmeyen token oluşabilir. Tokenizer dosyalarını ve özetlerini saklayın: aynı veriyle tekrarlanan bir Unigram eğitiminde dosya özeti değişti. Karşılaştırma model başarısı ölçümü değildir.

Pilot rastgele veya çeşitli bir örneklem değildir, yakın tekrarlar ve kaynağın önceden görülmüş olması olasıdır; sonuçlar Türkçe başarısını veya model kalitesini ölçmez. Makale için farklı kaynaklardan temiz, lisansı incelenmiş dengeli veri; bağımsız test; model eğitimi ve eşit hesap bütçeli görev testleri gereklidir.

Veri eleme kapsamı ve ön kaynak incelemesi için [KAYNAKLAR.md](KAYNAKLAR.md), oluşturulan başlangıç kümesinin büyüklüğü ve sınırları için [CORPUS-RAPOR.md](CORPUS-RAPOR.md) dosyasına bakın. Sınıflandırma lisans ya da kalite onayı değildir. `corpus.py` toplam veri boyutuna sabit bir sınır koymaz ve en az 5.000.000.000 bayt gerçek boş disk alanı bırakır; tek koşuda kaynak başına en fazla 20 sayfa alır (50 satır/sayfa; diyalog validation/test bölümlerinde en fazla 10 sayfa). Sayfaları kaynak SHA etiketli yerel önbelleğe kaydeder; kesintiden sonra yeni bir koşuda tekrar kullanır. Yeni koşu klasörü açar; eski dosyaları değiştirmez. Kaynaklardan metin bölümleri alır, birebir ve yakın tekrarları azaltır; bütün kaynaklarda seçilen pencerelerde e-posta, Türkiye cep telefonu ve etiketli kimlik/vergi numarası biçimlerini tarar; dil ve kaynak bakımından yaklaşık dengeler. Bu tarama bütün kişisel verileri tespit etmez ve kurgu belgeleri de eleyerek dağılımı değiştirir. Sürüm ve sınırlamalar her koşunun manifest dosyasında saklanır. Önbellekte gizlilik taramasından önceki ham metinler bulunabilir ve otomatik olarak yayımlanmamalıdır. Ağ erişim hataları veya eksik kaynak halinde tamamlanmış veri kümesi üretmez. Tek işlem kullanın; eşzamanlı yazımlar boş alan rezervini aşabilir. `verify_corpus.py` bölmeleri ve manifesti kontrol eder.

## Lisans

Projenin hak sahipleri tarafından bu lisansla sunulan içerikleri [Mistizik Community License 1.0](LICENSE) kapsamındadır. [Türkçe açıklama](LISANS-ACIKLAMA.md) lisansın yerine geçmez. Lisans OSI tarafından onaylanmamıştır; üçüncü taraf veri ve bağımlılıklar kendi şartlarına tabidir.

Eski başlangıç kümesi ilk sayfalar ve belge başına ilk 512 karakterle sınırlıdır; yeni koşular sayfaları kaynak boyunca aralıklı ve metin pencerelerini deterministik seçer. Günlük dil ve belge verileri sentetiktir. Günlük Türkçe, teknik metin ve gerçek belge çeşitliliğini temsil etmez. Veri kaynağının kendi şartlarını incelemeden model yayımlamayın; Dataset Viewer belirli bir revizyona sabitlenmez. Model eğitimi bu komutlarda yapılmaz.

Mevcut koşular, birebir ve SimHash filtrelerine ek olarak beş kelimelik dizilerin en az 0,7 Jaccard benzerliğinde ilk kaydı tutar (en az 10 farklı dizi gerekir). Önceki koşularda eşik 0,8 idi. Bu filtre tüm yakın tekrarları bulmaz ve dağılımı değiştirebilir. Eğitim ve doğrulama arasındaki ölçümü `python audit_overlap.py data/corpus-YYYYMMDDTHHMMSSZ --output data/overlap-yeni.json` ile tekrarlayın. Önceki pilotta saptanan örtüşmeler ve sınırlamalar [raporda](reports/README.md) açıklanmıştır.

`benchmark.py` sonuçları dil ve kaynak türüne göre ayırır; eğitim ve değerlendirme dosyalarının, tokenizerların SHA-256 özetlerini ve kullanılan kütüphane sürümünü kaydeder. Varsayılan değerlendirme `validation` bölümüdür; `--split test` yalnızca yöntem seçimi bitince kullanılmalıdır. Önceki pilotta test bölümüne bakılmış olduğundan o bölüm bağımsız nihai test değildir.
