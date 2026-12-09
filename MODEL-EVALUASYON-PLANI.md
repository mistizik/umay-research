# Umay model değerlendirme planı

Bu belge, tokenizer ölçümlerini model yeteneği ölçümlerinden ayıran ve mevcut Türkçe benchmark'ları güvenli biçimde kullanmak için gereken kapıları tanımlar. 8 Aralık 2026'da 0.6B Qwen3 ve 12B Mistral NeMo tabanlarında deneysel LoRA pilotları çalıştırıldı; bunlar Umay 1.0 veya yayıma hazır model değildir. Önceki geçici runtime'da üretilen 0.6B adapter arşivi kurtarılamadı. İki ayrı 12B pilot ZIP'i ise yerel Downloads klasöründe ve özel Google Drive'da SHA-256 ile doğrulanıp ZIP bütünlük kontrolünden geçirildi; L4 runtime yedekleme sonrasında kapatıldı. Onaylanmış geniş eğitim korpusu ve tamamlanmış nihai model değerlendirmesi hâlâ yoktur. 12B kısa pilotu ve artefakt durumu [devir raporunda](reports/umay-12b-qlora-pilot-handoff-20261208.md), 8 GiB sınama sonucu [GPU raporunda](reports/qlora-12b-8gib-cap-20261208.md) kayıtlıdır.

## Benchmark adayları ve bugünkü erişim

| Kaynak | Ölçtüğü alan | Kullanım kararı | Açık sınır |
|---|---|---|---|
| [TurkBench makalesi](https://arxiv.org/abs/2601.07020) | 21 alt görev, 8.151 örnek; bilgi, anlama, muhakeme, güvenlik, Türkçe dilbilgisi/sözcük ve talimat izleme | Genel Türkçe dış değerlendirme adayı. Resmî lider tablosuna gönderim, görev verisi ve şartları netleşince kullanılabilir. | Makalenin söylediği 8.151 örnek uzman doğrulamalı; ancak 7 Aralık 2026'da HF organizasyon sayfasında public dataset sayısı sıfırdı. Makale judge prompt'larını lider tablo nedeniyle yayımlamadığını söylüyor. Yerel çalıştırma ve tam tekrar üretim henüz mümkün değil. Makalenin CC BY-NC-SA beyanı tek başına benchmark veri kümelerinin lisansını belirlemez. |
| [Cetvel makalesi](https://arxiv.org/abs/2508.16431) ve [resmî uygulama](https://github.com/KUIS-AI/Cetvel) | 23 görev; çıkarımsal QA, çoktan seçmeli, sınıflandırma, NLI, çeviri, özetleme ve dilbilgisi düzeltme | Bileşen koşulları doğrulanmış görevler için geliştirme/karşılaştırma adayı. | Farklı mevcut veri kümelerini birleştiriyor. Depo kökünde lisans beyanı görünmüyor; verilerin kaynak lisansları ve Umay eğitim verisiyle örtüşmesi görev bazında incelenmeli. Model kıyası, Türkçe muhasebe/uzun belge başarısını doğrudan ölçmüyor. |
| [TWT morfoloji](reports/twt-morphology-lemma-group-20261207.json), [resmî test](reports/twt-morphology-official-test-20261207.json), [UD Turkish-BOUN](reports/ud-turkish-boun-tokenizer-20261207.json) | Lemma gruplu çekim biçimi ve söz dizimi/kelime bölünmesi proxy'leri | Tokenizer tanısı olarak korunmalı; genel model puanına karıştırılmamalı. | Token sınırı uyumu, doğal dil modeli kalitesi veya muhasebe başarısı değildir. Bazı veriler test amacıyla açıldığı için tokenizer/model eğitimi için kullanılmamalı. |
| [SIGMORPHON 2024 Türkçe çekim](reports/sigmorphon-2024-screen-20261207.json) | 380 lemma üzerinde çekim biçimi/paradigma tamamlama | Veri kökeni ve lisansı doğrulanana kadar benchmark kullanımını beklet. | Sabit repo ağacında lisans dosyası yok. Oracle sorguları puana ekleniyor ve sıfırlanamıyor; bu araştırmada oracle çağrısı yapılmadı. |
| [TR-DocVQA-Synth](https://huggingface.co/datasets/Ethosoft/TR-DocVQA-Synth/tree/1f1ee4ba172c85a461fcbb62d41ddb04831f9736) | Türkçe invoice/contract/offer görsellerinde doküman QA | Gelecekteki OCR/vision Fatrocu hattı için ayrı aday; mevcut metin Umay'ı doğrudan ölçmez. | CC BY 4.0 ve split ayırımı kart beyanı; bağımsız yapısal/source-record denetimi [raporda](reports/tr-docvqa-synth-content-audit-20261207.json). 53 soru/alan şablonu splitler arasında tamamen ortak; test herkese açık ve kör değil, image/OCR kalitesi ve gerçek belgelere aktarım sınanmadı. |
| Mistizik Fatrocu değerlendirme kümesi | Belge çıkarımı, hesaplama, kanıta bağlı cevap ve hata yönetimi | Sentetik metin faturaları için küçük, sürümlü geliştirme paketi ve puanlayıcı eklendi. | [v0.1](benchmarks/fatrocu/README.md) 24 sentetik örnek içerir: 18 toplamı açık, 3 toplamı eksik, 3 toplamı çelişkili belge. Bu yalnız geliştirme fixture'ıdır; OCR/PDF, uzun bağlam, gerçek vergi senaryoları ve insan tarafından kanıt değerlendirmesi yoktur. Gizli/erişim kontrollü final test kümesi henüz oluşturulmadı. |

Kaynak durumu ve lisanslarla ilgili bulgular [KAYNAKLAR.md](KAYNAKLAR.md#türkçe-llm-değerlendirme-adayları--7-aralık-2026) içinde tutulur. TurkBench makalesi benchmark'taki 7 üretim görevinin GPT-4o-mini ile yargılandığını ve prompt'ların paylaşılmadığını bildiriyor. Bu nedenle resmî skorlar kendi deneylerimizle birebir karşılaştırılabilir varsayılmamalı. Cetvel makalesi açık veri kümelerinin bir araya getirildiğini anlatıyor; her görev için veri kaynağı, lisans ve split doğrulaması gerekiyor.

## Değişmez deney kuralları

1. Temel modelin kimliği ve commit revizyonu, ağırlık ve tokenizer dosya karmaları, çalışma kodu, veri manifesti ve tüm bağımlılık sürümleri rapora yazılır. `main` gibi değişken referansla nihai sonuç yayımlanmaz.
2. Her deney eğitim/validation/test bölümlerini ve veri kaynağı revizyonlarını ayrı sabitler. Benchmark test soruları eğitim korpusuna, örnek prompt'larına, sentetik veri üreticisine veya tokenizer eğitimine alınmaz.
3. Önce temel model, sonra aynı sabit ayarlarla Umay ince ayarlı sürüm çalıştırılır. Model değişikliği, tokenizer değişikliği ve istem değişikliği aynı koşuda bir arada yapılmaz.
4. Her görev için istem şablonu, sistem mesajı, çözümleme ayarları, bağlam sınırı, örnek kimlikleri ve puanlama kodu sürümlenir. Üretim görevlerinde ham model yanıtı ve ayrıştırma hatası da özel raporda saklanır; yayımlanan özetler hassas örnek metinlerini içermez.
5. Skorlar görev bazında, dil ve kaynak gruplarına göre verilir. Tek bir bileşik puan başarısız görevleri gizlemek için kullanılmaz. LLM-yargıçlı puanlar yargıç modeli/sürümü/istemi, körleme ve insan doğrulama örneklemesiyle raporlanır.
6. Tekrarlı eğitim tohumları ve eşleştirilmiş örnek belirsizliği, mümkün olduğunda önceden belirlenmiş bootstrap yöntemiyle gösterilir. Küçük pilotlardan kesin üstünlük iddiası çıkarılmaz.
7. Eğitim ve test kaynakları arasındaki birebir/yakın tekrar araması, kaynak ailesi örtüşmesini ve kamu benchmark kontaminasyonunu tamamen dışlamaz; rapor bu sınırı açıkça belirtir.

## Umay sohbet duman testi v0.1

`benchmarks/umay-chat-smoke-v0.1.jsonl` selamlama, basit matematik, para toplama, iki yönlü çeviri, yazım düzeltme, belgeye bağlı alan çıkarımı, eksik bilgi, çelişkiyi işaretleme, biçim talimatı ve kısa özet için 12 sabit geliştirme istemi içerir. Dosya SHA-256: `7478416a803e1f4bff430b4ddec0086feef0bff2e8bf516803cbfa135aaf6b91`. `generate_umay_chat_predictions.py` tam model commit SHA'sını zorunlu tutarak sabit istemlerden greedy yanıt üretir ve temel model, adapter SHA-256, istem dosyası SHA-256 ve çözümleme ayarlarını her tahmin satırına yazar. Örnek: `python generate_umay_chat_predictions.py --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --disable-thinking --output /tmp/umay-base.jsonl`; adapter kıyası için `--adapter /path/to/adapter` eklenir. Ardından `python umay_chat_eval.py --predictions /tmp/umay-base.jsonl --output /tmp/umay-base-score.json` çalıştırılır.

Bu küçük, yayımlanmış duman testi genel kalite benchmark'ı değildir: bazı kelime/format kontrolleri false positive/negative üretebilir, doğal dil yeterliğini ve belge kanıtının anlamsal desteğini ölçmez; tüm çıktılarda insan incelemesi gerekir. Eğitim verisi veya istem ayarı seçmek için kullanılmamalı ve bu setin puanıyla yayın iddiası kurulmamalıdır. Yeni 0.6B yapılandırılmış-belge adaptörüne ve aynı revision'lı temel modele bu sabit 12 istem ayrıca uygulandı: adaptör 5/12, temel model 6/12 durumda bütün otomatik ekranlardan geçti. Bu küçük kontrol, adaptörün genel sohbeti iyileştirmediğini gösteriyor; bağımsız insan puanı değildir.

### CPU sohbet referansı

Sohbet için eğitilmiş [Qwen3.5-4B Q4_K_M GGUF](https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/blob/8d43d974efc48399cb58957ad49c8b26bf5a109c/Qwen3.5-4B-Q4_K_M.gguf) Intel i5-10210U üzerinde aynı 12 açık istemi tamamladı. llama.cpp 0.7.0 (`620d222`), dört CPU iş parçacığı, 2.048 token bağlam, greedy çözümleme ve düşünme kapalı kullanıldı. Model dosyası SHA-256 `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14`.

Her otomatik kontrolden geçen **10/12** örnek vardı. Çelişki ve talimat izleme örnekleri takıldı. Çelişki yanıtı 128 çıktı tokenı tavanına ulaştı. Ölçülen medyan üretim hızı 2,58 token/sn, istek süresi 19,45 sn, sunucunun tepe yerleşik belleği 6,23 GiB. Ham yanıtlar yerelde kaldı. Bu halka açık kısa referans ölçümü, Umay adaptörü veya Natural DEV24 karşılaştırmasının skoru olarak kullanılmaz.

### Yapılandırılmış belge kaydı pilotu

`prepare_tr_docvqa_sft.py` sabit TR-DocVQA-Synth train split'inden 3.000, ayrı validation split'inden 600 JSON kayıt QA'sı hazırlar; seçilen yanıtlar source-record değerlerine eşleştirilir. Ham dosyalar Git dışındaki `data/quarantine-trdocvqa-structured-sft-20261208-final/` karantinada, giriş ve örnek karmaları [hazırlık raporunda](reports/tr-docvqa-synth-structured-sft-prep-20261208.json) bulunur. Bu pilot OCR/görsel belge anlama çalışması değildir. Colab geçici diski oturum bittiğinde silinir: GPU hücresinden önce Drive'ı bağla ve klasörü oluştur (`from google.colab import drive; drive.mount('/content/drive')`, ardından `!mkdir -p /content/drive/MyDrive/Mistizik/Umay/pilots`). Deneme komutu: `python train_umay_sft_pilot.py --prepared-dir data/quarantine-trdocvqa-structured-sft-20261208-final --work-dir /content/umay-docpilot --persist-dir /content/drive/MyDrive/Mistizik/Umay/pilots --max-length 2048`. Betik manifestteki 3.000/600 örneği alır, arşivi SHA-256 ile doğrulayıp Drive'a atomik olarak kopyalar; klasör bulunamazsa GPU eğitimi başlamadan hata verir. Tahminleri aynı `eval.jsonl` ile üretip `score_tr_docvqa_sft.py` üzerinden belge türü/alan bazında karşılaştır. Bu, Qwen3-0.6B FP16-LoRA kısa bir geliştirme adımıdır; 8 GB/12B eğitimi veya geniş sohbet kalitesini kanıtlamaz.

## Fatrocu için gereken ürün testleri

Test belgeleri her biri tek bir değişmez kimlik ve altın cevapla saklanan, sentetik veya kullanımı açıkça izinli örneklerden kurulmalı. Başlangıç görevleri:

- **Alan çıkarımı:** tarih, belge numarası, tedarikçi, vergi alanları, kalem, miktar, birim fiyat, KDV ve toplamı yapılandırılmış şemaya çıkarma. Ölçütler alan bazlı precision/recall/F1 ve tam kayıt eşleşmesidir.
- **Hesap doğruluğu:** satır toplamı, indirim, KDV, yuvarlama ve genel toplamı kontrollü senaryolarda hesaplama. Doğru toplam oranı yanında farkın büyüklüğü ve hata türü raporlanır.
- **Kanıtlı cevap:** her çıkarılan iddianın belge sayfası/bölümü ve alıntı aralığını göstermesi. Kanıtsız iddia oranı ve kanıtın cevabı destekleme oranı ölçülür.
- **Belirsizlik ve abstain:** eksik, çelişkili veya düşük kaliteli belgede eksikliği söyleme ya da insan incelemesine yönlendirme. Yanlış kesin cevap ve gereksiz çekimserlik ayrı sayılır.
- **Uzun belge ve bağlam:** girdi uzunluğu kademeli artırılır; ilgili bilgiyi baştan/ortadan/sondan bulma, çelişki çözümü, atlanan kritik madde ve gecikme kaydedilir. 128k bağlam sınırı, uzun girdide doğru çalışma kanıtlanmadan destekleniyor denmez.
- **Tekrar kontrol:** aynı belgeyi bağımsız iki çıkarım veya hesap geçişiyle denetleme; ortak mod hatalarını bulmak için iki geçiş farklı yöntem ve kanıt şartı kullanmalı. İki aynı model yanıtı bağımsız doğrulama sayılmaz.

Yüksek etkili mali alanlarda sıfır kritik aritmetik/kimlik hatası küçük pilotta gerekli olsa da yeterli değildir; insan onayı, veri yönetişimi ve temsil gücü kanıtı olmadan otomatik işlem iddiası yapılmaz. Test erişimi ve ham metin tutulması ayrıca sınırlandırılır.

## Netleştirici soru ve yönlendirme — Lavoir-TR aday görevi

Lavoir-TR'nin e-Devlet ve SGK train bölümlerinden 8.260 satır sabit sürümle yerel karantinaya alındı. [Kaynak kartı](https://huggingface.co/datasets/moganai/lavoir-dialogues-tr/tree/c3131e58f600d054d07817f39920128071057d50) `target`ı konuşmada açıklanan kanıta göre exact posterior, `gold`u gizli tam profilin gerçek yönlendirme birimi olarak tanımlar; bu yüzden aynı görünen tam `state` için farklı `gold` bulunması beklenebilir, `target` ise bu incelemede aynı kaldı. Önceki birim posteriorları şemadan yeniden hesaplanıp doğrulandı; `oracle_voi` değerleri henüz bağımsız doğrulanmadı. Kullanılacak olursa `target` dağılımını koruyan kalibrasyon/soft-target görevi olarak değerlendirilip one-hot `gold` ile ikame edilmemeli.

Bu veri yalnızca hazır seçenekler arasından ekip seçme ve mevcut soru listesinden hangisini sormanın yararlı olduğunu tahmin etme becerisini kapsar; modeli açık uçlu soru yazdırmaz, genel Türkçe veya resmî politika doğruluğu öğretmez. Model tabanı karşılaştırmasında ayrı görev olarak tutulmalı: gizli `test_seen` ve `test_zeroshot` parçaları sürüm/lisans kontrolü yapılıp indirilmeden eğitim, prompt örneği veya ayar seçimine katılmamalı. Yayımlanmış Lavoir ağırlıklarının lisansı non-commercial olduğundan model ağırlıkları Umay temel modeli olarak kullanılmamalı; veri kartı CC BY 4.0 atfı gerektirir. [Lavoir yöntem/kod deposu](https://github.com/moganai/lavoir), [ham metin içermeyen tekrar denetimi](reports/lavoir-prompt-reuse-audit-20261207.json).

## Fatrocu geliştirme fixture'ı v0.1

`benchmarks/fatrocu/dev-v0.1.jsonl`, sabit 24 sentetik Türkçe fatura metni ve altın JSON alanlarını içerir. SHA-256: `98d931d392a66c0bf615a2d3b70353440400920960722b12503d6af36125a151`. Üretici, sabit prompt ve puanlayıcı `fatrocu_eval.py`, davranış testleri `test_fatrocu_eval.py` içindedir. Ölçüler JSON ayrıştırma, durum kararı, eksik/çelişkili örnekleri incelemeye yönlendirme, alan bazında eşleşme, ±0,01 TL aritmetik toleransı ve alıntının belgede birebir bulunmasıdır. Alıntı alt dizesi kontrolü anlamsal desteği doğrulamaz; insan değerlendirmesi gereklidir. Bu açık geliştirme setini eğitim verisine katma. Nihai karşılaştırma için ayrı, erişimi sınırlı ve henüz yayımlanmamış test örnekleri gerekir.

## Çalışma sırası ve tamamlanma ölçütü

1. Benchmark görevleri, lisansı, sürümü, split'i ve eğitim verisi sızıntı riski için envantere alınır; belirsiz görevler bekletilir.
2. Her seçilen görevde mevcut temel modelin sonucu alınır; benchmark'ın resmi çalıştırma/puanlama düzeni doğrulanır.
3. Tokenizer karşılaştırması TWT/BOUN ve aynı eğitim/validation belgelerinde ayrı raporlanır; tokenizer kararı yalnızca token sayısı veya morfem sınırı proxy'siyle verilmez.
4. Umay ince ayarından sonra aynı model görevi, aynı split, istem ve örnekleme ayarlarıyla tekrarlanır. Dış testlerin sonuçları eğitim ayarını seçmek için kullanılmaz.
5. Fatrocu için sabitlenmiş, izinli özel test seti ve altın etiketler oluşturulur; değişiklikler yeni sürüm olarak saklanır.
6. Nihai rapor yalnızca biten testleri, başarısız örnekleri, kaynak karmalarını ve eksikleri bildirir. Dar sentetik yapılandırılmış-kayıt görevi dışındaki genel model kalitesi için sonuç yoktur; TurkBench/Cetvel gibi bağımsız geniş benchmarklar çalıştırılmadı.

## Kaynaklar

- Toraman et al., [TurkBench](https://arxiv.org/abs/2601.07020), v2, 3 Şubat 2026. Makale: [HTML](https://arxiv.org/html/2601.07020v2); resmi organizasyon: [Hugging Face](https://huggingface.co/TurkBench).
- Er et al., [Cetvel](https://arxiv.org/abs/2508.16431), v1, 22 Ağustos 2025. Uygulama ve görev listesi: [KUIS-AI/Cetvel](https://github.com/KUIS-AI/Cetvel).
