# Umay veri hazırlık durumu — 8 Aralık 2026

## Karar

**Umay 1.0'ın genel Türkçe-İngilizce ön-eğitimi için onaylanmış bir veri kümesi henüz yok.** İndirilen büyük adaylar denetlenip karantinaya alındı; dar kapsamlı sentetik SFT adaylarıyla ayrı QLoRA pilotları çalıştırıldı. Bu pilotlar ana korpusu veya Umay 1.0'ı oluşturmaz.

| Aday | Mevcut kanıt | Kullanım durumu |
|---|---|---|
| `Ethosoft/Turkish_corpus` | Sabit `c85caaa392cd5d7857c1e902f71a9910b13850c2` revizyonunun 133/133 Parquet dosyası ve 9.310.333.786 baytı indirildi/hash doğrulandı. Tam tarama 6.650.000 satırın tek üst kaynaktan ve yalnızca `train` bölmesinden geldiğini gösterdi; sınırlı PII örüntüsü 197.054, telif sinyali 1.219.090 satırda eşleşti. | **Karantina.** Bunlar kesin ihlal sayıları değildir; kaynak hakları, mahremiyet ve kalite onayı yok. [Makine raporu](reports/ethosoft-turkish-corpus-full-audit-20261208.json). |
| `moganai/turkishfineweb2-cleaned` | 70,47 GB/203 shard için geçmiş tam yapısal/hash denetimi var. Güncel yerel kullanılabilirlik raporunda 203 beklenen parçanın yalnızca ikisi bulunuyor; bu çalışma alanında tam veri yok. Örneklerde mahremiyet örüntüsü sinyalleri ve üst kaynak hakları belirsizliği raporlandı. | **Karantina; yeniden indirilmeden işlenemez.** Tam yapısal denetim, eğitim izni veya kişisel verilerin temizlendiği anlamına gelmiyor. [Güncel yerel durum](reports/fineweb2-local-availability-20261207.json), [tam denetim](reports/fineweb2-full-audit-20261207.json). |
| `Uunan/turkish-knowledge-sft` | 5.000 train / 1.000 eval satırlı, hash'i sabitlenmiş sentetik alt küme. 12B QLoRA pilotı Colab L4'te çalıştı; aynı kaynaktaki held-out kayıp azaldı, fakat insan incelemesinde Türkçe ve görev hataları görüldü. | **Yalnızca pilot.** Yayıncı lisans beyanı ve sentetik cevap kalitesi bağımsız doğrulanmadı; bu veri genel ön-eğitim veya yayıma hazır model kanıtı değil. [Pilot raporu](reports/umay-12b-5k-sft-pilot-20261208.md). |
| `Ethosoft/TR-DocVQA-Synth` | Yapılandırılmış sentetik belge görevleri için 3.000 train / 600 eval satırlı, belge ve soru-şablonu ayrımı denetlenmiş aday; 12B L4 SFT denemesi var. | **Belge görevi pilotı.** Kaynak kayıtları JSON'dur, görüntü/OCR öğrenimi değildir; şablonlar kaynak split'lerinde ortak, test kör değildir. [Hazırlama raporu](reports/tr-docvqa-synth-structured-sft-prep-20261208.json). |
| `3nesdeniz/turkish-daily-dialogues-5k` | 3.950 train / 525 eval / 525 test satırı; sentetik çok turlu diyaloglar. Sabit 4B tokenizerla tüm train/eval satırları kodlandı; Kaggle T4 üzerinde 32+32 satır ve dört adımlı 7,75 GiB sınır simülasyonu geçti. | **Yalnızca teknik pilot.** İnsan dil/cevap kalitesi incelemesi yok; doğal veya gerçek konuşma verisi sayılmaz; genel korpus ya da Umay 1.0 eğitimi değildir. [Hazırlama raporu](reports/turkish-daily-dialogues-sft-prep-20261208.json), [pilot ölçümü](reports/kaggle-qwen35-4b-daily-dialogues-pilot-20261208.json). |

## Eğitim durumu ve sıradaki kapılar

- 12B üzerinde kısa SFT pilotları yapılmıştır; bunlar Mistral-Nemo tabanlı adaptörlerdir. Ayrıca Qwen3.5-4B ile 32 sentetik sohbet örneğinde dört optimizer adımlı QLoRA denemesi Kaggle T4 üzerinde 7,75 GiB allocator simülasyonunda geçti. Bunların hiçbiri sıfırdan eğitilmiş Umay değildir; 128k eğitim veya gerçek 8 GiB RTX 4060 uygunluğu gösterilmedi. [4B pilot ölçümü](reports/kaggle-qwen35-4b-daily-dialogues-pilot-20261208.json).
- Bu koşu tamamlandıktan sonra Kaggle oturumu durduruldu; şu anda devam eden bir eğitim doğrulanmıyor.
- Önce kaynak zinciri ve yeniden dağıtım koşulları netleşmeli; mahremiyet filtreleri kapsamı belirtilerek uygulanmalı; dil, tekrar ve benchmark sızıntısı taranmalı; train/eval/test ayrımı kaynak ve doküman kimliğine göre kurulmalı.
- Genel korpus kabul kapısı tamamlanana kadar sentetik/alan-özel SFT adayları yalnızca pilot olarak etiketlenmeli. Eğitim pilotı, veri lisansını veya kaliteyi onaylamaz.

Kullanılan raporlar ham örnek metinlerini içermez. Otomatik PII/telif eşleşmeleri yalnızca sinyaldir; negatif tarama da temizlik kanıtı değildir.
