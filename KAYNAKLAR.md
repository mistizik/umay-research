# Veri ön incelemesi — 4 Aralık 2026

## Kapsam ve sınırlamalar

Hugging Face Türkçe etiketli 3.231 kayıt, yalnızca eldeki metaveri üzerinden `triage.py` ile sınıflandırıldı: 1.554 aday, 302 ek inceleme, 1.375 bekletilen. Bayraklar örtüşür: lisans belirsiz 838, olası benchmark 296, erişim kısıtlı 189, kısıtlı lisans 242. Bunlar **izin veya kalite kararı değildir**. Kişisel veri, kaynak hakları, benchmark örtüşmesi ve örnek içeriği henüz bütün kümelerde kontrol edilmedi. Dil, modalite ve lisans etiketleri yanlış/eksik olabilir. Otomatik kurallar güvenli listedeki bütün benchmarkları yakalayamaz ve hatalı işaretleyebilir.

`data/adaylar.csv` kaynakların tamamını, sınıflandırmayı ve bayrakları içerir. İndirilen örnekler eğitim için onaylanmamıştır; ham içerik Git dışında tutulur. Yeniden yayımlanan ve aynı kök veriyle oluşturulan kümeler bağımsız kaynak sayılmaz.

## İncelenen başlangıç adayları

| Kaynak | Olası rolü | Bulgular ve açık işler |
|---|---|---|
| [Türkçe FineWeb2 Cleaned](https://huggingface.co/datasets/moganai/turkishfineweb2-cleaned) | Genel Türkçe metin | Kart ODC-By bildiriyor, yaklaşık 63 milyon satır ve 70,5 GB gösteriyor; web kaynaklarının içeriği ve hakları ayrıca incelenmeli. Normal satır API'si büyük satır grubu yüzünden 422 verdi; ilk 10 satır önizleme API'sinden alındı. |
| [Türkçe sentetik belgeler](https://huggingface.co/datasets/moganai/turkish-synthetic-documents) | Fiş, fatura ve resmî belge dili | Kart CC BY 4.0 ve sentetik 200 bin belge bildiriyor. İlk 10 metin yerel incelenmek üzere alındı; alan doğruluğu ve kişisel veri iddiaları doğrulanmadı. Görseller indirilmedi. |
| [VeriPazarı arşivi](https://huggingface.co/datasets/veripazari/turkish-synthetic-documents) | Aynı sentetik belge kaynağının aynası | Kart orijinalin MoganAI olduğunu söylüyor. Tekrarı eğitim havuzuna katmamak için aynı kök kaynak olarak işaretlenmeli. |
| [ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | Günlük Türkçe adayı | Kart ve önizlemede gerçek forum bağlantıları var. Kaynak hakları ve kişisel veri riski incelenmeden eğitime veya yayıma alınmamalı. |
| [Turkish corpus 100B](https://huggingface.co/datasets/hasankursun/turkish-corpus-100b) | Büyük Türkçe derlem | Kart Apache-2.0 etiketi gösterse de önizleme FineWeb-2 kaynaklı web sayfaları gösteriyor. Üst kaynakla örtüşme ve içerik hakları araştırılmalı. |

Türkçe–İngilizce dengeli, ayrı eğitim ve test metinleri henüz oluşturulmadı. Bu kaynaklar özellikle seçilmiş birkaç ön örnektir; en iyi veya tüm adayları temsil ettikleri iddia edilmez. Model eğitimi ve tokenizer deneyleri için RTX 4060 bilgisayara erişim bekleniyor.

## Tokenizer için başlangıç kaynakları

- [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia): Türkçe ve İngilizce `20231101` sürüm konfigürasyonları. Dataset kartındaki lisans etiketleri CC BY-SA 3.0 ve GFDL; kaynak şartları ve atıflar belge düzeyinde ayrıca değerlendirilmelidir.
- [MoganAI Turkish Synthetic Documents](https://huggingface.co/datasets/moganai/turkish-synthetic-documents): sentetik belge metinleri, kartta CC BY 4.0. Fiş ve fatura çeşitlerine ait kurgu verinin doğruluğu ve gerçek hayata benzerliği bağımsız doğrulanmamıştır.
- [Turkish Daily Dialogues 5K](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k): sentetik günlük diyaloglar, kartta CC BY 4.0. Üreticinin train/validation/test ayrımı korunur. Sentetik metin gerçek konuşmaların yerine temsil edici bir örneklem sayılamaz.

`corpus.py` bu kaynakları kullanır. Veri ve tokenizer çıktıları `data/` altında yerel kalır. Kaynak kartlarında verilen iddialar bağımsız hukuki inceleme anlamına gelmez. Özellikle forumlar ve genel web kaynakları, kişisel veri ve kaynak hakları araştırılmadan başlangıç kümesine katılmaz. Kaynak depo SHA'ları koşu öncesi/sonrası kaydedilir; satır sunucusu sürüme sabitli olmadığı için bunlar kesin içerik sabitlemesi değildir. Satırların kaynağı, URL'si varsa, bölüm bilgisi, lisans etiketi ve normalize içerik özeti her kayıtta tutulur.

## Genişletilmiş kart taraması

4 Aralık 2026 tarihli sonraki taramada API 3.232 Türkçe etiketli kayıt döndürdü; önceki envanter 3.231 idi. `audit_cards.py` herkese açık kart metaverisini ve API'nin döndürdüğü, en fazla 1.500 karakterlik açıklamaları taradı. Bu kuralların son uygulamasında **1.238 aday**, **490 ek inceleme** ve **1.504 bekletilen** kayıt var. Açıklamada olası benchmark sinyali görülenler bekletilir; hassas içerik sinyali veya açıklama eksikliği bulunan adaylar ek incelemeye alınır. Sinyaller bağlamı anlamadığı için yanlış pozitif ve yanlış negatif üretebilir.

Ayrıca 406 kayıtta belirtilmiş üst kaynak, 524 açıklamada sentetik/üretilmiş içerik ifadesi, 177 açıklamada hassas içeriğe ilişkin ifade, 404 açıklamada olası değerlendirme ifadesi ve 238 kayıtta boş açıklama işaretlendi. Bu sayılar birbirleriyle örtüşür. Sinyal, kaynağın gerçekten riskli veya temiz olduğunu kanıtlamaz; kartta “kişisel veri yok” yazması bile işaret oluşturabilir. Yerel ayrıntılı sonuç `data/kart-denetimi-20261204T154928Z-v3.jsonl` dosyasındadır; kaynakların tamamının satırları veya eksiksiz dataset kartları incelenmemiştir.

## Sınırlı satır önizlemesi

Önceki aday sıralamasından 40 kaynağın ilk train konfigürasyonu ve en fazla 10 satırı için sütunlar ve basit metin sinyalleri incelendi; 39 kaynağa ulaşıldı, birinde servis hatası oluştu ve 38 kaynakta 40 karakterden uzun metin tespit edildi. Önizleme ham içerikleri ayrı olarak kaydedilmedi; sadece sayısal ve yapısal özetler `data/icerik-onizleme.jsonl` içindedir. Basit e-posta/Türkiye cep telefonu örüntülerine eşleşme olmaması kişisel veri bulunmadığını göstermez. 40 küme tüm adayları temsil etmez ve hiçbiri sırf bu kontrolle eğitime onaylanmış sayılmaz.

Önizleme listesinde `Atilla00/truthful_qa_tr` ve `AtlasPolat/yks2024` olası değerlendirme kaynakları görüldü; bu bulgudan sonra isim filtresi genişletildi ve güncel v3 kart taramasında bekletildiler. Diğer değerlendirme kümelerinin de kaçabileceği unutulmamalıdır.
