# Umay ve İye araştırması

## Amaç

Umay 1.0, Türkçe ağırlıklı iki dilli, 8 GB VRAM hedefli ilk modeldir. Şu anda model, mimari ve eğitim yöntemi seçilmiş ya da eğitilmiş değildir. Evdeki Windows/RTX 4060 makinesine erişim ve kaynak sınırları doğrulandıktan sonra uygulanacaktır.

Tokenlaştırıcı adayları için çalışma adları: Su İyesi (BPE), Ateş İyesi (Unigram) ve Yer İyesi (WordPiece). İsimler yöntemlerin üstünlüğünü ifade etmez. BPE dilbilgisini bildiği varsayılmaz.

## Çalışma sırası

1. `data/envanter.csv` içindeki tüm kaynakları lisans, tür, içerik ve erişim yönünden gözden geçirilebilir otomatik sınıflandırma ile ele. Mevcut koleksiyon yalnızca metadata envanteri ve Wikipedia pilotudur; otomatik seçim/20 GB sınırlı büyük indirme henüz yapılmadı.
2. İzinleri incelenmiş, Türkçe, İngilizce, günlük yazım, teknik metin ve karışık dil kapsayan kaynaklardan eğitim, doğrulama ve gizli test kümeleri oluştur. Kaynak ve lisansları koru, birebir ve yakın tekrarları, değerlendirme sızıntısını denetle.
3. BPE, Unigram ve WordPiece adaylarını aynı metin, bölme ve karşılaştırılabilir sözlük bütçesinde eğit. İlk prototipte ortak byte-level ön işleme bulunur; WordPiece dekoderi ile kayıpsız dönüş özellikle doğrulanmalıdır.
4. Dil ve metin türüne göre token/byte, dizide token sayısı, bilinmeyen token, tam geri dönüş, hız, sözlük ve embedding maliyetini ölç. Düşük token sayısı tek başına en iyi model anlamına gelmez.
5. Anlamlı model karşılaştırması için aynı mimari, veri ve açıkça belirtilen eşit hesap bütçesiyle küçük modeller eğit; eğitim token sayısı ve işlenen metin hacmi farklı bütçeler olabileceğinden açık raporla. Türkçe ve İngilizce görevleri, günlük yazımı, bağlamı, VRAM kullanımını ve hızı ölç. Farklı tohumlarla belirsizliği göster.
6. Yöntemleri, sürümleri, veri kaynaklarını, sınırlamaları ve olumsuz sonuçları raporla. Adil model deneyleri tamamlanmadan nihai tokenizer kararı verme. Seçim yeni kanıtla yeniden değerlendirilebilir.

Mevcut `benchmark.py`, ilk 500 Wikipedia satırına dayanan deney düzeneği taslağıdır; henüz çalıştırılmamıştır. Yayınlanabilir benchmark veya model kalite sonucu değildir. Bilinmeyen token ve metin geri dönüş hataları dahil raporlanır. Doküman hash bölmesi yakın tekrar veya kaynak sızıntısını çözmez.

## Daha uzun vade

Kullanıcının planladığı model ailesi: Umay → Erlik → Ülgen → Kayra → Tengri. İsim sırası teknik özellik veya performans vaadi değildir. Tengri için agent becerileri hedefleniyor. Umay yeterli seviyeye ulaştığında, deney kayıtları ve eğitim işlerini tekrar çalıştırmayı kolaylaştıran bir harness geliştirilecek; kapsamı o aşamada gerçek ihtiyaçlara göre belirlenecek.
