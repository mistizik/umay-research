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
