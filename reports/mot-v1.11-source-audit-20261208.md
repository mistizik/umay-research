# MOT v1.11 Türkçe-İngilizce kaynak taraması — 8 Aralık 2026

## Sonuç

BLT Lab'in [Multilingual Open Text (MOT) v1.11](https://github.com/bltlab/mot/releases/tag/v1.11) yayınındaki iki Türkçe VOA ve bir İngilizce VOA arşivini indirdim. İndirme boyutları kaynak yayınındaki değerlerle eşleşti; SHA-256 özetleri [makine raporunda](mot-v1.11-source-audit-20261208.json) sabitlendi. Sıkıştırılmış toplam 1,40 GB; seçilen haber JSON'ları açıldığında 5,56 GB.

Tam yapısal/dil/tekrar taraması 538.068 makale kaydı ve 1.353.913.905 gövde karakteri buldu. NFKC + casefold + whitespace normalizasyonuyla başlık ve gövdenin SHA-256 değerleri karşılaştırıldığında 434.246 farklı kayıt parmak izi kaldı; 103.822 kayıt aynı metin tekrarına karşılık geldi. Tek kaynak içi tekrar 455 kayıt; tekrarların çoğu iki Türkçe VOA sitesinde aynalanan haberlerden geliyor. Türkçe kaynakların birleşik dosya sayısını doğrudan veri hacmi saymamak bu yüzden önemli.

Boş gövde, URL/tarih alanı eksikliği veya site diliyle öngörülen dil arasında uyuşmazlık çıkmadı. 19.954 kayıtta gövde 500 karakterden kısaydı. E-posta örüntüleri 301 makalede, bilerek geniş tutulmuş telefon benzeri sayı örüntüleri 78.431 makalede işaretlendi; bunlar doğrulanmış kişisel veri değildir. Telefon taraması tarih/sayı gibi içerikleri de yakalayabilir, dolayısıyla bu sayılar bir temizlik ölçümü değildir. İnsan örnek incelemesi ve daha dar kişisel veri denetimi gerekli.

## Kaynak ve kapsam sınırı

MOT makalesi VOA kaynak metinlerini ABD federal çalışanlarının üretimi nedeniyle kamu malı olarak tanımlar; AP, AFP ve Reuters gibi kamu malı olmayan haberlerin otomatik yöntemlerle dışlandığını bildirir. MOT proje deposu veri derlemesini CC BY 4.0 olarak tanımlar. Bu olumlu kaynak beyanı, burada indirilen her güncel kaydın kökenini ve mahremiyetini tek tek kanıtlamaz. v1.11 güncel arşivleri 2025'e kadar uzanıyor; bu yüzden 2022 tarihli makaledeki kaynak eleme süreci güncel alt kümeye örneklemle doğrulanmalı. Atıf ve kaynak bildirimi korunmalı.

Veri yalnızca VOA haberlerinden oluşuyor; konu, yazım tarzı ve bakış çeşitliliği sınırlı. Bu tarama near-dedup, çapraz dilde çeviri eşleşmesi, benchmark sızıntısı, olgusal kalite veya insan tarafından mahremiyet kontrolü yapmadı. 1,35 milyar karakter de tek başına 12B bir temel modeli sıfırdan eğitmek için yeterli bir genel korpus olduğunu göstermiyor.

**Karar: indirme ve ilk teknik tarama tamamlandı; veri karantinada bir kaynak adayıdır, Umay 1.0 eğitim kümesi değildir.** Bu kaynak başka temiz ve çeşitli kaynaklarla birleştirilmeden, train/validation/test doküman ve zaman bazlı ayrılmadan ve hak/mahremiyet incelemesinden geçmeden eğitime alınmamalı.

## Yeniden üretilebilirlik

- Sürüm: `v1.11`, yayın commit'i `9204cad`
- Arşivler: `tur_amerikaninsesi.tgz`, `tur_voaturkce.tgz`, `eng_voanews.tgz`
- Yöntem: arşiv yolları önce absolute/`..`/link üyeleri için tarandı; yalnız `article/*.json` kayıtları parse edildi; başlık + paragraf metninin normalize edilmiş SHA-256 özetiyle tam tekrar sayıldı.
- Ham metin örnekleri Git deposuna veya rapora yazılmadı. İndirilen arşivler Git tarafından yok sayılan `data/quarantine-mot-v1.11/releases/` klasöründedir.
- Her arşivin byte boyutu ve SHA-256 özeti, kayıt sayıları ve otomatik sinyaller JSON raporundadır.

Kaynaklar: [MOT v1.11 yayını](https://github.com/bltlab/mot/releases/tag/v1.11), [MOT veri/Lisans açıklaması](https://github.com/bltlab/mot), [MOT LREC 2022 makalesi](https://www.lrec-conf.org/proceedings/lrec2022/pdf/2022.lrec-1.224.pdf).
