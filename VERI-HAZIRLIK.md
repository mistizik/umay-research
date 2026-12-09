# Umay veri hazırlık durumu — 8 Aralık 2026

## Karar

**Umay 1.0'ın genel Türkçe-İngilizce ön-eğitimi için onaylanmış bir veri kümesi henüz yok.** İndirilen büyük adaylar denetlenip karantinaya alındı; dar kapsamlı sentetik SFT adaylarıyla ayrı QLoRA pilotları çalıştırıldı. Bu pilotlar ana korpusu veya Umay 1.0'ı oluşturmaz.

| Aday | Mevcut kanıt | Kullanım durumu |
|---|---|---|
| `bltlab/mot` v1.11 | İki Türkçe ve bir İngilizce VOA arşivi indirildi ve SHA-256 ile sabitlendi: 538.068 haber kaydı, 1,35 milyar gövde karakteri. NFKC/casefold tam tekrar taramasında 434.246 farklı başlık-gövde parmak izi kaldı; tekrarların çoğu Türkçe VOA sitelerinin aynalanmış haberleri. E-posta ve geniş telefon benzeri sayı örüntüleri yalnız otomatik sinyal olarak raporlandı. | **Karantinada kaynak adayı.** Yalnızca tek haber kuruluşu; near-dedup, insan mahremiyet/hak örneklemesi ve konu çeşitliliği incelemesi yok. 12B temel model için yeterli genel korpus değil. [Tam tarama](reports/mot-v1.11-source-audit-20261208.md), [makine raporu](reports/mot-v1.11-source-audit-20261208.json). |
| `Ethosoft/Turkish_corpus` | Sabit `c85caaa392cd5d7857c1e902f71a9910b13850c2` revizyonunun 133/133 Parquet dosyası ve 9.310.333.786 baytı indirildi/hash doğrulandı. Tam tarama 6.650.000 satırın tek üst kaynaktan ve yalnızca `train` bölmesinden geldiğini gösterdi; sınırlı PII örüntüsü 197.054, telif sinyali 1.219.090 satırda eşleşti. | **Karantina.** Bunlar kesin ihlal sayıları değildir; kaynak hakları, mahremiyet ve kalite onayı yok. [Makine raporu](reports/ethosoft-turkish-corpus-full-audit-20261208.json). |
| `moganai/turkishfineweb2-cleaned` | 70,47 GB/203 shard için geçmiş tam yapısal/hash denetimi var. Güncel yerel kullanılabilirlik raporunda 203 beklenen parçanın yalnızca ikisi bulunuyor; bu çalışma alanında tam veri yok. Örneklerde mahremiyet örüntüsü sinyalleri ve üst kaynak hakları belirsizliği raporlandı. | **Karantina; yeniden indirilmeden işlenemez.** Tam yapısal denetim, eğitim izni veya kişisel verilerin temizlendiği anlamına gelmiyor. [Güncel yerel durum](reports/fineweb2-local-availability-20261207.json), [tam denetim](reports/fineweb2-full-audit-20261207.json). |
| `Uunan/turkish-knowledge-sft` | 5.000 train / 1.000 eval satırlı, hash'i sabitlenmiş sentetik alt küme. 12B QLoRA pilotı Colab L4'te çalıştı; aynı kaynaktaki held-out kayıp azaldı, fakat insan incelemesinde Türkçe ve görev hataları görüldü. | **Yalnızca pilot.** Yayıncı lisans beyanı ve sentetik cevap kalitesi bağımsız doğrulanmadı; bu veri genel ön-eğitim veya yayıma hazır model kanıtı değil. [Pilot raporu](reports/umay-12b-5k-sft-pilot-20261208.md). |
| `Ethosoft/TR-DocVQA-Synth` | Yapılandırılmış sentetik belge görevleri için 3.000 train / 600 eval satırlı, belge ve soru-şablonu ayrımı denetlenmiş aday; 12B L4 SFT denemesi var. | **Belge görevi pilotı.** Kaynak kayıtları JSON'dur, görüntü/OCR öğrenimi değildir; şablonlar kaynak split'lerinde ortak, test kör değildir. [Hazırlama raporu](reports/tr-docvqa-synth-structured-sft-prep-20261208.json). |
| `3nesdeniz/turkish-daily-dialogues-5k` | 3.950 train / 525 eval / 525 test satırı; sentetik çok turlu diyaloglar. Sabit 4B tokenizerla tüm train/eval satırları kodlandı; Kaggle T4 üzerinde 32+32 satır ve dört adımlı 7,75 GiB sınır simülasyonu geçti. | **Yalnızca teknik pilot.** İnsan dil/cevap kalitesi incelemesi yok; doğal veya gerçek konuşma verisi sayılmaz; genel korpus ya da Umay 1.0 eğitimi değildir. [Hazırlama raporu](reports/turkish-daily-dialogues-sft-prep-20261208.json), [pilot ölçümü](reports/kaggle-qwen35-4b-daily-dialogues-pilot-20261208.json). |

### İki dilli sohbet adayı: Akisame v1.0

Sabit `f4c0ebe5e145939b5ba7d21b36f9548bab98b272` dosyasında 15.499 satır var; karttaki bileşen sayılarının toplamı 12.495 ve kaynak dağılımı yerel dosyayla uyuşmuyor. `<think>`, tool ve system içeriği olan alt kümeler Umay 1.0'ın basit sohbet hedefi için uygun değil. `No Robots` bileşeni CC BY-NC; Türkçe upstream bu denetimde 401 döndürdü; SmolTalk lisans zinciri bağımsız doğrulanmadı. Bu aday eğitime onaylanmadı. [Denetim](reports/akisame-sft-audit-f4c0ebe5.md), [makine raporu](reports/akisame-sft-audit-f4c0ebe5.json).

**Umay 1.0 için ön pilotta kullanılabilecek iki dilli SFT adayı hazırlandı:** 11.520 satır (9.074 train / 1.275 validation / 1.171 test), Türkçe ve İngilizce sistem istemleriyle. 3.170 Türkçe örnek Turkish Chat Max'ten, 5.000 sentetik Türkçe günlük diyalogdan, 3.350 İngilizce ilk yanıt örneği OASST1'den geliyor. [Hazırlık raporu](reports/umay10-chat-sft-candidate-20261208.md), [hash manifesti](reports/umay10-chat-sft-candidate-20261208.json).

Bu aday **insan kalite incelemesi, bağımsız lisans/atıf onayı veya kör dış benchmark olmadan nihai yayıma uygun sayılmaz**. Türkçe kaynaklar sentetik; OASST1 İngilizce tarafında yalnız ilk tur çiftleri var. Akisame ve OASST1'in Türkçe kısmı uygun bulunmadı.

OASST1'in sabit hazır dışa aktarımında 41.305 İngilizceye karşı yalnız 37 Türkçe mesaj (9 ağaç) var; iki dilli eğitim için Türkçe payı yetersiz. [Ölçüm ve tekrar komutu](reports/oasst1-language-coverage-fdf72ae.md), [toplu rapor](reports/oasst1-language-coverage-fdf72ae.json).

`prepare_oasst_train_continuations.py` mevcut 2.657 İngilizce eğitim satırının 986'sı için aynı ağaçtan ikinci bir kullanıcı ve asistan dönüşü seçti. İlk tur ve kayıt kimliği korundu. İkinci tur adayları topluluk inceleme etiketi, asistan sırası ve mevcut içerik filtrelerinden geçti. Eski tek turlu satırların yerine kullanılabilecek bu alternatifler özel inceleme klasöründe tutuluyor. DEV24'ün 10 İngilizce kullanıcı dönüşüyle tam ve yakın eşleşme bulunmadı. NeMo tokenizer'ı 986 adayın her birinde iki asistan bitişi buldu. Bir aday 2.048 tokenı aştı. İnsan kalite ve kullanım incelemesi bekleniyor.

### Özgün sohbet adayının ikinci incelemesi

72 sohbetin tamamında AI ile ikinci bir içerik incelemesi yapıldı. Dört hedef yanıt ve ölçütü düzeltildi. Özel pilot yeniden üretildi. 24 eğitim ve 8 izleme örneği sabit Qwen 4B tokenizer'ıyla 61–342 token aralığında. İnsan kalite incelemesi ve kullanım kararı bekleniyor.

`audit_chat_dev_overlap.py` DEV24'ün 32 kullanıcı dönüşünü, özgün 72 sohbetin ve ayrı 9.074 satırlık iki dilli adayın eğitim istemleriyle karşılaştırdı. İki karşılaştırmada da aynı dil içinde 0 normalize tam eşleşme ve 0 yakın eşleşme bulundu. Yakın eşleşme, iki tarafta en az beş farklı kelime üçlüsü ve yüzde 80 kapsama gerektirir. Kontrol anlamca benzer yeniden yazımları veya eğitim öncesi sızıntıyı dışlamaz. DEV cevap anahtarı işleme alınmadı.

## Eğitim durumu ve sıradaki kapılar

- Sabit Mistral NeMo tokenizer'ının şablonu, eğitim için tamamlanmış konuşmayı biçimlendirirken sistem mesajını atıyordu. [Model kodundaki düzeltme](https://github.com/mistizik/umay/commit/88542f3) sistem mesajını son kullanıcı dönüşüne ekler ve bu öneki modelin kendi üretim şablonuyla eşleştirir. 72 özgün sohbet ile iki dilli adayın 9.074 eğitim satırı kodlandı. Her asistan dönüşünde bir bitiş tokenı hedefte kaldı. 2.048 tokenı aşan üç satırın tümü İngilizceydi. Bu üç satır için kesme veya daha uzun eğitim penceresi kararı açık. Kontrol CPU'da yalnız tokenizer ile yapıldı.

- 12B üzerinde kısa SFT pilotları yapılmıştır; bunlar Mistral-Nemo tabanlı adaptörlerdir. Ayrıca Qwen3.5-4B ile 32 sentetik sohbet örneğinde dört optimizer adımlı QLoRA denemesi Kaggle T4 üzerinde 7,75 GiB allocator simülasyonunda geçti. Bunların hiçbiri sıfırdan eğitilmiş Umay değildir; 128k eğitim veya gerçek 8 GiB RTX 4060 uygunluğu gösterilmedi. [4B pilot ölçümü](reports/kaggle-qwen35-4b-daily-dialogues-pilot-20261208.json).
- Bu koşu tamamlandıktan sonra Kaggle oturumu durduruldu; şu anda devam eden bir eğitim doğrulanmıyor.
- MOT v1.11 bu çalışma alanına indirildi ve ilk teknik taramadan geçti; henüz karantinada. İnsan hak/mahremiyet örneklemesi, yakın tekrar ve benchmark sızıntısı incelemesi, kaynak çeşitliliği ve belge/zaman bazlı split yapılmalı. Diğer büyük adaylarda da kaynak zinciri ve yeniden dağıtım koşulları netleşmeden veri eğitim için onaylanmamalı.
- Genel korpus kabul kapısı tamamlanana kadar sentetik/alan-özel SFT adayları yalnızca pilot olarak etiketlenmeli. Eğitim pilotı, veri lisansını veya kaliteyi onaylamaz.

Kullanılan raporlar ham örnek metinlerini içermez. Otomatik PII/telif eşleşmeleri yalnızca sinyaldir; negatif tarama da temizlik kanıtı değildir.
