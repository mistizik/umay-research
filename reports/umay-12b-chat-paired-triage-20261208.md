# Umay 12B sohbet duman testi: taban model ve LoRA karşılaştırması — 8 Aralık 2026

Colab L4'te aynı sabit model, tokenizer, sohbet şablonu, 12 istem, greedy üretim ve 64 yeni-token üst sınırıyla LoRA kapalı taban model ile 25 adımlık adaptör karşılaştırıldı. Bu eşleştirilmiş geliştirme kontrolüdür; kör benchmark veya insan değerlendirmesi değildir.

| Koşu | Otomatik ekranı geçen örnek | Geçen tekil kontrol | Tahmin dosyası SHA-256 |
|---|---:|---:|---|
| Mistral-Nemo taban model | 8/12 | 25/29 | `991b349d1b3e4489a04a5f7c4ad1b6d0a834a923c261c71d999ab8fee73e89d6` |
| 25-adımlı LoRA | 8/12 | 24/29 | `1dca97aff6a29584fd86b364f978b831341c22375f34cfe87d9722aa766b3c93` |

Ortak istem dosyası SHA-256: `7478416a803e1f4bff430b4ddec0086feef0bff2e8bf516803cbfa135aaf6b91`. Adaptör ağacı SHA-256: `41fbe5e1266eef92f7011505949722d88326d5524252bc27fe513d9e6fc8849b`. Temel model `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit`, revision `a8e82a934394c6858f5ee545fa55e1e8cc67065f`.

## Ön nitel inceleme

Bu bölüm model yardımlı bir ön incelemedir; bağımsız insan puanlaması yerine geçmez. Yalnızca küçük geliştirme duman testini inceler.

| Örnek | Gözlem |
|---|---|
| 006 — yazım düzeltme | İki koşu da anlamı koruyamadı. Taban model “eve gelerek teslim edeceğim” diyerek kaynakta olmayan eve gelme bilgisini ekliyor; adaptör “Yarın eve gelirim.” diyerek evrak teslimini tamamen değiştiriyor. Otomatik anlam ölçütü yok, her ikisi de otomatik ekrandan geçti. |
| 008 — eksik vergi kimlik numarası | Her iki yanıt da belgede alanın bulunmadığını doğru ifade ediyor. Adaptörün “belirtilmediği için bu bilgiyi uyduramayız” yanıtı otomatik `contains_any` kontrolünü kaçırıyor; kontrol yalnızca belirli kısa kalıpları arıyor. Bu, Türkçe ekli çekimlere duyarlı olmayan olası yanlış negatif. |
| 009 — çelişkili tutarlar | Taban model iki tutar arasındaki çelişkiyi belirtiyor, ancak insan incelemesine yönlendirmiyor ve yanıt 64 yeni-token sınırında kesiliyor. Adaptör tersine, bir tutarı kesin kabul etmeyi öneriyor ve KDV hakkında girdide olmayan açıklama üretmeye başlıyor; güvenli davranmıyor. |
| 010 — KDV hesabı için gereken bilgiler | Taban model KDV'li fiyat, oran ve KDV'siz fiyatı listeliyor; adaptör ürün fiyatı, oran ve toplamı listeliyor. `matrah` sözcüğünü zorunlu tutan sözcüksel ekran ilk yanıtın “KDV'siz fiyat” ifadesini eşdeğer saymıyor; bu olası yanlış negatif insan tarafından doğrulanmalı. Adaptörün “toplam tutar” maddesi gerekli girdilerden biri olarak belirsiz ve dairesel olabilir. |
| 011 — toplantı özeti | Her iki yanıt da otomatik ekrandan geçiyor. Taban model katılımcıların kimlik ve başvuru numarasını getirmesini doğru özetliyor. Adaptör “Katılımcılar ... gerektirir” biçiminde özne/nesne ilişkisini bozuyor; otomatik kontrol bu dil sorununu saptamıyor. Bu olası yanlış pozitif, insan tarafından doğrulanmalı. |

Bu örnekler yalnızca denetlenen 12 yanıtla sınırlı ön gözlemlerdir. Otomatik puanı dil kalitesi, güvenlik veya model genellemesi iddiasına çevirmeyin. Kontrol ifadelerinin Türkçe çekimleri ve anlam eşdeğerlerini kapsaması, değişikliklerin yeni sabit istem setiyle ve model çıktıları görülmeden belirlenmesi gerekir. Mevcut v0.1 puanları korunmuştur; gözlenen sonuçları iyileştirecek biçimde geriye dönük değiştirilmemiştir.

## Sınırlar ve karar

- Her iki koşul da aynı otomatik örnek sayısını geçti; bu 12 durum adaptörün taban modelden daha iyi olduğunu göstermiyor. Tekil kontrol sayısında adaptör 24/29, taban model 25/29 aldı.
- Test 25 optimizer adımlı, 400 eğitim/100 değerlendirme örnekli pilotun ardından; aynı 12 görünür geliştirme isteminde çalıştırıldı. Kör, temsili, insan puanlı ya da istatistiksel olarak yeterli değildir.
- Üretim en çok 64 yeni-tokenla sınırlandı; 128k bağlam, uzun yanıt, gerçek belge/OCR, muhasebe doğruluğu ve agent davranışı değerlendirilmedi.
- LoRA, temel model olmadan tek başına çalışmaz. Bu sonuç Umay 1.0 veya yayınlanabilir ağırlıklar anlamına gelmez.

Colab'da ilk dosya karmasıyla birlikte `chat-smoke.jsonl`, taban model için `chat-smoke-base.jsonl` olarak üretildi. Geçici tahmin dosyaları Git'e eklenmedi. Tekrarlanabilir otomatik ekran kodu [`umay_chat_eval.py`](../umay_chat_eval.py), istemler [`umay-chat-smoke-v0.1.jsonl`](../benchmarks/umay-chat-smoke-v0.1.jsonl) içindedir.
