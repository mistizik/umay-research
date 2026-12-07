# Umay ve İye araştırması

## Amaç

Umay 1.0, Türkçe ağırlıklı iki dilli ilk model hedefidir. Güncel kullanıcı tercihi 12 milyar parametre, 4-bit QLoRA ve 128k azami bağlamdır; bunlar henüz tamamlanmış eğitim veya doğrulanmış çalışma özellikleri değildir. WSL üzerindeki RTX 4060 ortamına erişim, küçük ölçekli sıfırdan eğitim ve QLoRA altyapı denemeleri doğrulandı; nihai Umay modeli, mimarisi ve eğitim yöntemi henüz seçilmedi veya eğitilmedi.

Tokenlaştırıcı adayları için çalışma adları: Su İyesi (BPE), Ateş İyesi (Unigram) ve Yer İyesi (WordPiece). İsimler yöntemlerin üstünlüğünü ifade etmez. BPE dilbilgisini bildiği varsayılmaz.

## Mistizik vizyonu ve Fatrocu

Amaç genel sohbet modellerini taklit etmek değil; Türkçe belgeleri inceleyip muhasebe ve diğer masa başı süreçlerde insana destek sunan, becerileri ve araçları olan açık kaynaklı bir sistem geliştirmektir. İngilizce desteği korunur. Öncelikli kullanım alanı, gerçekçi örnekler ve kullanıcı ihtiyacıyla sınanarak seçilecektir.

Fatrocu, belge ve fiş işlemede olası ilk uygulama/harness adayıdır; bunun entegrasyonu henüz tasarlanmadı veya yapılmadı. Belge ve fiş verileri cihazdan çıkmamalıdır. Yapılandırılmış XML gibi girdiler mümkün olduğunda uygun ayrıştırıcılarla işlenir; PDF ve görüntüler için çıkarma/OCR ihtiyaçları ayrıca ölçülür. Çıktıların kaynak sayfası ve kanıtı, belirsiz alanları ve eksik bilgileri gösterilmelidir. Düzenlenebilir taslak ve insan onayı esas alınır; ödeme, dış sistem kaydı veya geri döndürülemez işlem otomatik yapılmaz. Bu bir ilk tasarım hedefidir, mevzuata uygunluk iddiası değildir.

İki veya üç kez aynı modele sormak, aynı hatayı tekrarlayabileceği için doğruluğu garanti etmez. Kontrol; kaynakla karşılaştırma, şema ve sayısal tutarlılık gibi bağımsız ve görevle ilgili doğrulamalara dayanmalı, uyuşmazlıklar insana gösterilmelidir. Başarı alan çıkarım doğruluğu, kritik hata, kaynak kanıtı, yanıltıcı kesinlik, manuel düzeltme ve işlem süresi gibi ölçümlerle sınanır. Sistem istemleri davranışı yönlendirir; doğrulama ve izin sınırlarının yerini almaz.

## Çalışma sırası

1. `data/envanter.csv` içindeki tüm kaynakları lisans, tür, içerik ve erişim yönünden gözden geçirilebilir otomatik sınıflandırma ile ele. Metadata envanteri ve ön adaylar tarandı. `corpus.py` sabit toplam boyut sınırı olmadan, en az 5 GB gerçek boş alan rezervi koruyarak seçilmiş dört kaynak konfigürasyonundan sınırlı örnek alır; tüm adayların lisans ve içerik incelemesi değildir.
2. İzinleri incelenmiş, Türkçe, İngilizce, günlük yazım, teknik metin ve karışık dil kapsayan kaynaklardan eğitim, doğrulama ve gizli test kümeleri oluştur. Kaynak ve lisansları koru, birebir ve yakın tekrarları, değerlendirme sızıntısını denetle.
3. BPE, Unigram ve WordPiece adaylarını aynı metin, bölme ve karşılaştırılabilir sözlük bütçesinde eğit. İlk prototipte ortak byte-level ön işleme bulunur; WordPiece dekoderi ile kayıpsız dönüş özellikle doğrulanmalıdır.
4. Dil ve metin türüne göre token/byte, dizide token sayısı, bilinmeyen token, tam geri dönüş, hız, sözlük ve embedding maliyetini ölç. Düşük token sayısı tek başına en iyi model anlamına gelmez.
5. Anlamlı model karşılaştırması için aynı mimari, veri ve açıkça belirtilen eşit hesap bütçesiyle küçük modeller eğit; eğitim token sayısı ve işlenen metin hacmi farklı bütçeler olabileceğinden açık raporla. Türkçe ve İngilizce görevleri, günlük yazımı, bağlamı, VRAM kullanımını ve hızı ölç. Farklı tohumlarla belirsizliği göster.
6. Yöntemleri, sürümleri, veri kaynaklarını, sınırlamaları ve olumsuz sonuçları raporla. Adil model deneyleri tamamlanmadan nihai tokenizer kararı verme. Seçim yeni kanıtla yeniden değerlendirilebilir.

Mevcut `benchmark.py`, doğrulanmış corpus klasörünün train ve varsayılan olarak validation dosyalarını kullanır; test seçeneği açıkça belirtilmelidir. İlk tarihli koşu için [TOKENIZER-PILOT.md](TOKENIZER-PILOT.md), sonraki ön deneyler için [raporlar](reports/README.md) dosyasına bakın. Bunlar yayınlanabilir benchmark veya kesin model kalite sonucu değildir. Bilinmeyen token ve metin geri dönüş hataları dahil raporlanır. Doküman hash bölmesi ve yakın tekrar filtreleri tüm kaynak sızıntılarını çözmez.

## Türkçe model değerlendirme kapsamı

Tokenizer pilotu ile Umay model kalitesi değerlendirmesini ayrı tut. [TurkBench](https://arxiv.org/abs/2601.07020), 8.151 örnek ve 21 alt görevle bilgi, anlama, muhakeme, içerik güvenliği, Türkçe dilbilgisi/sözcük bilgisi ve talimat takibini kapsıyor; çalışma EACL 2026 SIGTURK'te kabul edilmiş. [Cetvel](https://arxiv.org/abs/2508.16431) 23 görevi yedi başlık altında topluyor; resmî [KUIS-AI uygulaması](https://github.com/KUIS-AI/Cetvel) soru-cevap, çoktan seçmeli, çıkarım, sınıflandırma, çeviri, özetleme ve dilbilgisi düzeltme görevlerini yürütüyor. Erişim, lisans, sızıntı ve Fatrocu ölçümleri için [model değerlendirme planı](MODEL-EVALUASYON-PLANI.md) hazırlandı. TurkBench verisi 7 Aralık 2026'da HF org sayfasında yayımlanmamış görünüyordu; resmî judge istemleri de makaleye göre kapalı. Cetvel görevleri mevcut benchmark'ları birleştiriyor; bileşen lisansları/split'leri ve eğitim örtüşmesi doğrulanmadan kullanılmamalı.

İlk aşamada bu paketleri yeniden üretmek yerine, lisansları ve gizli test erişimi doğrulanabildiği ölçüde temel model ve Umay değerlendirmesi için dış kıyas olarak kullan. Her görev için kaynak sürümünü, lisansı, split'i, istem şablonunu ve puanlama kodunu sabitle; test sorularını tokenizer/model eğitimine veya prompt örneklerine katma. Bu genel Türkçe kıyaslar hedefimizdeki uzun muhasebe belgeleri, alan çıkarımı, kanıta dayalı cevap ve kritik hata ölçümlerini tek başına kapsamıyor. Bunlar için ayrıca izinli ya da sentetik belgelerle, ham içerikleri yayımlanmayan sabit bir Fatrocu değerlendirme kümesi gerekir. Önceki kıyas veri kümeleri eğitim kaynaklarıyla örtüşebilir; bağımsızlık varsayma.

## Daha uzun vade

Kullanıcının planladığı model ailesi: Umay → Erlik → Ülgen → Kayra → Tengri. İsim sırası teknik özellik veya performans vaadi değildir. Tengri için agent becerileri hedefleniyor. Umay yeterli seviyeye ulaştığında, deney kayıtları ve eğitim işlerini tekrar çalıştırmayı kolaylaştıran bir harness geliştirilecek; kapsamı o aşamada gerçek ihtiyaçlara göre belirlenecek.

## Gelecek araştırması: Mixture of Experts

MoE'de yönlendirici tokenları seçilen uzman katmanlara gönderir; her token için tüm ağırlıklarla hesap yapılmaz. Bu, toplam parametrenin VRAM'e otomatik sığacağı anlamına gelmez: uzman ağırlıkları bellekte tutulur veya RAM/diskten taşınır ve bu hız maliyeti doğurabilir. Eğitim ve çıkarımın bellek ve hesap gereksinimleri ayrı ölçülmelidir. Mimari fikirler önce küçük pilotlarda elenir; ilk sohbet modelinin 9–12B hedefi ve gerçek belge görevleri ayrıca sınanır. MoE ancak güvenilir temel ölçümlerden sonra araştırılır. Uzmanların kendiliğinden muhasebe veya başka bir işe ayrışacağı varsayılmaz.

## Güncel araştırma durumu — 7 Aralık 2026

RTX 4060/8 GB WSL2 ortamında küçük bir sıfırdan model eğitimi, Qwen'in kendi tokenizer'ıyla iki adımlık 4-bit LoRA denemesi, 92 milyon parametreli kapasite denemesi ve sentetik verilerle kontrol noktasından devam denemesi çalıştı. Bunların sınırları [GPU-ORTAMI.md](GPU-ORTAMI.md) dosyasındadır; hiçbiri Umay 1.0 eğitimi veya gerçek görev başarısı değerlendirmesi değildir.

Farklı ön filtrelerle oluşturulmuş küçük korpuslar, üç tokenizer'ın birden çok tohumla küçük model karşılaştırmaları, Wikisource üzerinde tanı ve Qwen tokenizer referansı [raporlarda](reports/README.md) bulunur. Korpusların büyük bölümü sentetik ve kaynak hakları/mahremiyet incelemesi tamamlanmamıştır. Önceden kullanılan test veya tanı verileri nihai bağımsız değerlendirme sayılmaz. Özel lisans henüz hukuki incelemeden geçmedi.

7 Aralık'ta Hugging Face'in Türkçe etiketli dataset kartları yeniden tarandı: 3.275 kaydın 1.519'u hold, 1.240'ı candidate, 516'sı review olarak sınıflandırıldı. Beyan edilmiş kaynak bağlantıları yönlü denetlenince 7 candidate ek review'e indirildi; son sayılar 1.519 hold, 1.233 candidate, 523 review. Yalnızca kart metaverisi ve en fazla 1.500 karakterlik açıklama tarandı; lisans, içerik kalitesi, mahremiyet veya sızıntı onayı değildir. Finans/belge odaklı kartların ayrıntısı [raporda](reports/hf-dataset-card-audit-20261207.json). Ham metni saklamayan satır örneklemesi sentetik Türkçe belge verisinden 60, kurumsal finans tablolarından 180 ve test-only FISCUS fixture'larından 25 satıra ulaştı. Kurumsal tablolardaki viewer hatası nedeniyle o tarama kesildi. FISCUS küçük-split örneklemesindeki pencere çakışması düzeltildi; [düzeltilmiş rapor](reports/fiscus-workflow-fixture-screen-20261207T1317Z.json) ve hata notu [kaynaklarda](KAYNAKLAR.md) kayıtlı. Eğitim için kaynak onayı ve içerik doğruluğu hâlâ açık.


## Güncel model hedefi — 7 Aralık 2026

İlk Umay hedefi 12B, 4-bit QLoRA ve 128k azami bağlam olarak belirlendi. 128k, modelin desteklemesi istenen üst bağlam sınırıdır; her eğitim örneğinin 128k olması veya 128k QLoRA eğitiminin donanımda sığdığı henüz doğrulanmadı. 12B denemesinde RTX 4060/8 GB üzerinde yalnızca 128 tokenlık sentetik tek adım çalıştı ve VRAM boşluğu çok azdı. [Mistral NeMo, Gemma 3, Qwen3 ve Qwen3.5 için güncel aday karşılaştırması](EGITIM-STRATEJISI.md#temel-model-adayları--karşılaştırma-gerekir-seçim-yapılmadı) eklendi; hiçbir temel model seçilmedi. Bellek hesabı ve uygulanabilir aşamalar [GPU-ORTAMI.md](GPU-ORTAMI.md#128k-qlora-eğitim-belleği-ve-uygulanabilir-yol) dosyasında. Uzun bağlam fit/hız denemesi, gerçek model/veri eğitimi ve 128k kalite değerlendirmesi açık işlerdir.

Mevcut korpus `reports/corpus-quality-audit-20261207.json` ile bütünlük ve sınırlı kalite taramasından geçti; yaklaşık 0,75 MB kısa pencereden ve dört kaynak yapılandırmasından ibaret olduğundan 12B eğitim verisi değildir.


7 Aralık 2026'da veri yazımındaki sabit 20 GB tavan kaldırıldı. Yazıcı, gerçek dosya sistemi boş alanı 5 GB rezervin altına inecekse yazmayı durdurur. Bu değişiklik mevcut `corpus.py` örnekleme hattını tam-dataset indiricisine dönüştürmez; seçilmiş sayfalardan kısa pencereler almaya devam eder.

FineWeb2 için sabit ana revizyonun Hub LFS SHA-256 değerlerini ve dönüştürülmüş shard'larla eşleşmesini kaydeden [kaynak hash aracı](pin_fineweb2_hashes.py) ile indirilen baytları bu hash'lerle doğrulayan, ham metin saklamayan [tam korpus denetim aracı](audit_fineweb2.py) eklendi. Canlı Hub API'sinde 203/203 shard'ın boyut ve hash'i eşleşti; kaynak hash'leri uzak manifestte. 7 Aralık 2026 tarihli [tam denetim](reports/fineweb2-full-audit-20261207.json) 203/203 shard ve 63.260.614 satırın bütünlük/şema taramasını tamamladı. Sınırlı PII desenleri çok sayıda satırda eşleşti; kaynak hakları, kapsamlı mahremiyet, kalite ve benchmark sızıntısı çözülmediği için veri karantinada ve eğitim onayı yok. Ayrıntılar [KAYNAKLAR.md](KAYNAKLAR.md) içindedir.

12B QLoRA için araştırma temelli aşamalı eğitim planı [EGITIM-STRATEJISI.md](EGITIM-STRATEJISI.md) dosyasına eklendi. Öneri, tokenizer/veri/model seçimlerini kanıtla ayrı ayrı doğrulamayı ve 128k bağlamı eğitim dizisi varsaymamayı esas alır; model veya veri henüz eğitim onayı almış değildir.

Tokenizer ile hazır temel modelin uyumluluğu ayrıca netleştirildi: QLoRA başlangıcında temel modelin kendi tokenizer'ı kullanılmalı; özel tokenizer'ı aktarmak embedding eşleme/başlatma ve devam eğitimi gerektirir. Sözlük genişletme, tam aktarım ve sıfırdan ön eğitim ayrı deneylerdir; bu araştırma Su İyesi/BPE veya başka bir adayı seçmiş değildir. [Karar ve kaynaklar](EGITIM-STRATEJISI.md#tokenizer-ile-temel-model-uyumu).
