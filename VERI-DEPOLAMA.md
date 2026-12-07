# Veri hazırlama ve kalıcı depolama

## Karar

Veri hazırlığı yerel makinede yapılır. Kalıcı, yeniden kullanılabilir çıktılar Drive'da tutulur. GitHub deposu yalnızca kodu, kaynak/revizyon bilgilerini, manifestleri, hash'leri ve denetim raporlarını taşır; ham veri, karantina verisi ve eğitim örnekleri Git'e eklenmez.

Yerel disk bütün kaynakları tutmak için yeterli değilse kaynak veri küçük shard'lar halinde alınır ve her shard yerelde işlenir. Tek bir büyük indirmeyi veya bütün kaynak koleksiyonunu yerelde saklamak varsayılan değildir. Kaynak Hugging Face'te erişilebilir kaldığı sürece sabit revizyon ve dosya hash'i ile yeniden indirilebilir.

## Shard işleme akışı

1. Kaynak deposu, sabit revizyon, dosya yolu, boyut, beyan edilen lisans ve izin belirsizlikleri manifestte kaydedilir.
2. Tek seferde bir shard indirilir. Beklenen boyut ve SHA-256 doğrulanmadan içerik işlenmiş sayılmaz.
3. Dil, biçim, tekrar, gizlilik sinyali ve görev kalitesi denetimleri yerelde çalışır. Denetim sonucu ve kod sürümü manifestte tutulur; ham örnek metni raporlara yazılmaz.
4. Kabul edilen veya inceleme bekleyen çıktı sınıfına göre ayrı, bölümlenmiş Parquet/JSONL shard'ları üretilir. Her çıktı için boyut ve SHA-256 kaydedilir.
5. Shard Drive'a kopyalanır. Hedefteki boyut ve SHA-256 yerelden tekrar doğrulanır; doğrulama bitmeden yerel geçici dosya silinmez.
6. Tamamlanan shard'lar, durumları ve hash'leri manifestte saklanır. Kesmelerden sonra yalnızca eksik veya doğrulaması başarısız shard'lar yeniden işlenir.

Lisansı, gizlilik durumu veya içerik kalitesi çözümlenmemiş kaynaklar `quarantine` olarak kalır ve eğitime otomatik katılmaz. Bir shard'ın Drive'a kopyalanması eğitim onayı veya yayımlama izni anlamına gelmez.

## Drive ve Colab

Drive kalıcı depolama/backup hedefidir; eğitim dosya sistemi değildir. Colab'ın resmî notları, Drive üzerinden küçük ve sık I/O işlemlerinin hata veya kota sorunları çıkarabileceğini ve Drive'ı runtime'a bağlamanın geniş dosya erişimi verdiğini belirtiyor. Eğitimden önce yalnızca seçilmiş ve onaylanmış shard'lar geçici Colab çalışma diskine alınır, boyut/hash doğrulanır ve eğitim oradan yapılır. Drive kotası işlem öncesi yeniden kontrol edilir; kota Gmail ve Photos ile paylaşılır.

Drive kopyası kaybolursa önce kaynak deposunun sabit revizyonu yeniden kontrol edilir; yeniden indirme ve hash doğrulaması yapılır. Kaynağı silinmiş veya revizyonu değişmiş dosya için manifestteki eski hash, içeriği geri getirmez. Bu nedenle erişilemeyen özel kaynaklar için Drive kopyası tek yedek olarak kabul edilmez.

Kaynak ve sınırlamalar: [Colab FAQ: Drive mount ve I/O](https://research.google.com/colaboratory/faq.html), [Google AI Plus depolama](https://one.google.com/about/google-ai-plans/?hl=tr).
