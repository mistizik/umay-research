# Umay ve İye araştırması

## Amaç

Umay 1.0, Türkçe ağırlıklı iki dilli, 8 GB VRAM hedefli ilk modeldir. Şu anda model, mimari ve eğitim yöntemi seçilmiş ya da eğitilmiş değildir. Evdeki Windows/RTX 4060 makinesine erişim ve kaynak sınırları doğrulandıktan sonra uygulanacaktır.

Tokenlaştırıcı adayları için çalışma adları: Su İyesi (BPE), Ateş İyesi (Unigram) ve Yer İyesi (WordPiece). İsimler yöntemlerin üstünlüğünü ifade etmez. BPE dilbilgisini bildiği varsayılmaz.

## Mistizik vizyonu ve Fatrocu

Amaç genel sohbet modellerini taklit etmek değil; Türkçe belgeleri inceleyip muhasebe ve diğer masa başı süreçlerde insana destek sunan, becerileri ve araçları olan açık kaynaklı bir sistem geliştirmektir. İngilizce desteği korunur. Öncelikli kullanım alanı, gerçekçi örnekler ve kullanıcı ihtiyacıyla sınanarak seçilecektir.

Fatrocu, belge ve fiş işlemede olası ilk uygulama/harness adayıdır; bunun entegrasyonu henüz tasarlanmadı veya yapılmadı. Belge ve fiş verileri cihazdan çıkmamalıdır. Yapılandırılmış XML gibi girdiler mümkün olduğunda uygun ayrıştırıcılarla işlenir; PDF ve görüntüler için çıkarma/OCR ihtiyaçları ayrıca ölçülür. Çıktıların kaynak sayfası ve kanıtı, belirsiz alanları ve eksik bilgileri gösterilmelidir. Düzenlenebilir taslak ve insan onayı esas alınır; ödeme, dış sistem kaydı veya geri döndürülemez işlem otomatik yapılmaz. Bu bir ilk tasarım hedefidir, mevzuata uygunluk iddiası değildir.

İki veya üç kez aynı modele sormak, aynı hatayı tekrarlayabileceği için doğruluğu garanti etmez. Kontrol; kaynakla karşılaştırma, şema ve sayısal tutarlılık gibi bağımsız ve görevle ilgili doğrulamalara dayanmalı, uyuşmazlıklar insana gösterilmelidir. Başarı alan çıkarım doğruluğu, kritik hata, kaynak kanıtı, yanıltıcı kesinlik, manuel düzeltme ve işlem süresi gibi ölçümlerle sınanır. Sistem istemleri davranışı yönlendirir; doğrulama ve izin sınırlarının yerini almaz.

## Çalışma sırası

1. `data/envanter.csv` içindeki tüm kaynakları lisans, tür, içerik ve erişim yönünden gözden geçirilebilir otomatik sınıflandırma ile ele. Metadata envanteri ve ön adaylar tarandı. `corpus.py` 20 GB üst sınırı ve 5 GB disk rezerviyle seçilmiş dört kaynak konfigürasyonundan sınırlı örnek alır; tüm adayların lisans ve içerik incelemesi değildir.
2. İzinleri incelenmiş, Türkçe, İngilizce, günlük yazım, teknik metin ve karışık dil kapsayan kaynaklardan eğitim, doğrulama ve gizli test kümeleri oluştur. Kaynak ve lisansları koru, birebir ve yakın tekrarları, değerlendirme sızıntısını denetle.
3. BPE, Unigram ve WordPiece adaylarını aynı metin, bölme ve karşılaştırılabilir sözlük bütçesinde eğit. İlk prototipte ortak byte-level ön işleme bulunur; WordPiece dekoderi ile kayıpsız dönüş özellikle doğrulanmalıdır.
4. Dil ve metin türüne göre token/byte, dizide token sayısı, bilinmeyen token, tam geri dönüş, hız, sözlük ve embedding maliyetini ölç. Düşük token sayısı tek başına en iyi model anlamına gelmez.
5. Anlamlı model karşılaştırması için aynı mimari, veri ve açıkça belirtilen eşit hesap bütçesiyle küçük modeller eğit; eğitim token sayısı ve işlenen metin hacmi farklı bütçeler olabileceğinden açık raporla. Türkçe ve İngilizce görevleri, günlük yazımı, bağlamı, VRAM kullanımını ve hızı ölç. Farklı tohumlarla belirsizliği göster.
6. Yöntemleri, sürümleri, veri kaynaklarını, sınırlamaları ve olumsuz sonuçları raporla. Adil model deneyleri tamamlanmadan nihai tokenizer kararı verme. Seçim yeni kanıtla yeniden değerlendirilebilir.

Mevcut `benchmark.py`, doğrulanmış corpus klasörünün ayrı train ve test dosyalarını kullanacak deney düzeneği taslağıdır; küçük veriyle bir ön koşuda çalıştırılmıştır; bkz. TOKENIZER-PILOT.md. Yayınlanabilir benchmark veya model kalite sonucu değildir. Bilinmeyen token ve metin geri dönüş hataları dahil raporlanır. Doküman hash bölmesi yakın tekrar veya kaynak sızıntısını çözmez.

## Daha uzun vade

Kullanıcının planladığı model ailesi: Umay → Erlik → Ülgen → Kayra → Tengri. İsim sırası teknik özellik veya performans vaadi değildir. Tengri için agent becerileri hedefleniyor. Umay yeterli seviyeye ulaştığında, deney kayıtları ve eğitim işlerini tekrar çalıştırmayı kolaylaştıran bir harness geliştirilecek; kapsamı o aşamada gerçek ihtiyaçlara göre belirlenecek.

## Gelecek araştırması: Mixture of Experts

MoE'de yönlendirici tokenları seçilen uzman katmanlara gönderir; her token için tüm ağırlıklarla hesap yapılmaz. Bu, toplam parametrenin VRAM'e otomatik sığacağı anlamına gelmez: uzman ağırlıkları bellekte tutulur veya RAM/diskten taşınır ve bu hız maliyeti doğurabilir. Eğitim ve çıkarımın bellek ve hesap gereksinimleri ayrı ölçülmelidir. 8 GB hedefinde küçük yoğun model ve görev araçları ilk karşılaştırma noktasıdır; küçük MoE ancak güvenilir temel ölçümlerden sonra araştırılır. Uzmanların kendiliğinden muhasebe veya başka bir işe ayrışacağı varsayılmaz.

## Oturum durumu — 4 Aralık 2026

RTX 4060/8 GB WSL2 ortamında PyTorch CUDA ileri/geri yayılımı ve optimizasyon adımı doğrulandı; ayrıntılar GPU-ORTAMI.md dosyasında. Transformers, PEFT, Accelerate ve bitsandbytes içe aktarıldı. 4-bit QLoRA eğitimi henüz denenmedi: WSL SSH bağlantısı kapandı. Bu deney Umay 1.0 veya Su İyesi eğitimi değildir ve hazır modelin kendi tokenizer'ını kullanır.

Kaynaklar boyunca aralıklı sayfalar ve deterministik metin pencereleri kullanan `corpus-20261204T165527Z` kümesi yerel makinede hazır, bütünlüğü kontrol edildi ve WSL'ye aktarıldı. Üç tokenizer ile doğrulama ve sentetik tanı sonuçları `reports/` altındadır. Önceki pilot test bölümünü kullandığından bu bölüm nihai bağımsız test olarak gösterilemez; yeni bağımsız değerlendirme gereklidir. Veri küçük, kısmen sentetik ve hak/mahremiyet incelemesi tamamlanmamıştır.

Sonraki oturumda önce yerel ve uzak Git durumunu ve WSL SSH erişimini kontrol et. WSL erişimi sağlandığında iki adımlık 4-bit QLoRA donanım denemesini çalıştır, adaptör dosyasını ve VRAM kullanımını doğrula. Ardından daha geniş ve izinleri incelenmiş veriler, bağımsız test ve eşit hesap bütçeli model karşılaştırması üzerinde çalış. Umay 1.0 henüz eğitilmedi.

Not: Uzak çalışma kopyasında bu oturumda denemek için elle kopyalanmış ve henüz Git ile eşitlenmemiş dosyalar bulunabilir. Bunları silmeden veya sıfırlamadan önce değişiklikleri GitHub'daki sürümle karşılaştır.
