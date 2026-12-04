# Tokenizer pilotu — 4 Aralık 2026

Bu bir **altyapı ve küçük ölçekli ön deneydir**; yöntem veya model kalitesi hakkında nihai sonuç değildir. İlk koşuda WordPiece çözücüsünde hata bulundu, düzeltildi ve bu sayfadaki ikinci koşu sonuçları alındı. Bu ön deney test bölümünü kullandığı için bu bölüm artık bağımsız nihai test olarak sunulamaz. Diğer koşunun sonuçları karşılaştırmaya dahil değildir.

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
