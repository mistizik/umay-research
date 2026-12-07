# Umay için eğitim stratejisi

Araştırma özeti — 7 Aralık 2026

## Karar özeti

Umay 1.0'ı sıfırdan 12B model olarak eğitmek yerine, izinleri ve Türkçe başarısı ölçülmüş mevcut bir temel modeli seçip kendi tokenizer'ıyla devam etmeyi hedefleyelim. Kullanıcının 12B/4-bit QLoRA/128k hedefi korunuyor; fakat 128k eğitim dizisi hedefi değil, modelin desteklemesi istenen azami bağlamdır. Bu öneri eğitim planıdır; temel model, veri kümesi ve tokenizer henüz onaylanmış değildir.

- QLoRA, 4-bit temel ağırlıkları dondurup gradyanları LoRA adaptörlerine aktarır. Modelin genel bilgi ve dil yeteneğini baştan kazandırmaz; bunları hazır temel modelden devralır. [QLoRA](https://arxiv.org/abs/2305.14314)
- 12B parametre için Chinchilla'nın yaklaşık 20 eğitim tokenı/parametre ölçekleme bulgusu, sıfırdan ön eğitimde kabaca 240B token demektir. Bu evrensel bir kural değildir; hesap bütçesi ve veri kalitesi sonucu değiştirir. TurkishFineWeb2 kartının beyan ettiği 37,76B token bundan çok düşüktür ve henüz bağımsız doğrulanmamıştır. Bu veriyle QLoRA uyarlaması yapılabilir; 12B temel model ön eğitimi tamamlanmış olmaz. [Chinchilla](https://arxiv.org/abs/2203.15556)
- Yaklaşık 70,47 GB kaynağın tamamını körlemesine eğitime vermek yerine; izin, gizlilik, tekrar, kalite ve değerlendirme sızıntısı taramasından geçirip kaynak türüne göre örneklemek gerekir. Phi-1 seçilmiş ve sentetik ders verileriyle küçük model eğitiminin potansiyelini gösteriyor; sonuçları Türkçe genel modele veya aynı veri oranlarına doğrudan taşınamaz. [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644)

## Temel model adayları — karşılaştırma gerekir, seçim yapılmadı

| Aday | Yayınlanan özellik | Umay için açık risk / inceleme |
|---|---|---|
| [Mistral NeMo Instruct 12B](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407) | Apache-2.0; 12B; native 128k; 9 dil listelenmiş. | Mevcut L4 QLoRA ölçümümüz buna ait; 4k'da yalnızca 0,54 GiB VRAM boş kaldı. Dil listesinde Türkçe yok. [Mistral API kataloğu](https://docs.mistral.ai/models/mistral-nemo-12b-24-07) 24.07 modelini deprecated işaretleyip yeni entegrasyonlara Ministral 3 8B öneriyor; bu, HF açık ağırlık deposunun kapandığı anlamına gelmez, ancak modelin bakım durumunu aday değerlendirmesine katmak gerekir. |
| [Gemma 3 12B IT](https://huggingface.co/google/gemma-3-12b-it) | 12B; 128k; 140+ dil beyanı. | Google Gemma Terms, dağıtımda kullanım kısıtlarını sonraki kullanıcılara aktarmayı ve Gemma şartları bildirimini gerektiriyor. Bu nedenle yalnızca Mistizik özel lisansıyla dağıtılabilecekmiş gibi ele alınamaz. |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | Apache-2.0; 14,8B; 100+ dil beyanı; 32k native, 131k YaRN. | 12B hedefinden büyük ve 128k için uzatılmış RoPE ayarı gerekir; Türkçe belge başarısı ayrıca ölçülmeli. |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0; 9B dil modeli; 262k native; model kartı 201 dil/diyalekt kapsaması ve hibrit Gated DeltaNet/GQA mimarisi bildiriyor. | 12B hedefinden küçük. Model kartındaki çok dilli sonuçlar toplu ölçümlerdir, Türkçe özel sonucu değildir. Kaggle'da temel model, Transformers 5.24/bitsandbytes 0.50.2 ile 4-bit dönüşüm sırasında 7,14 GiB süreç sınırını aşıp yüklenemedi; henüz LoRA veya eğitim adımı yok. |

### Uzun bağlam için yeni aday: Qwen3.5-9B — 7 Aralık 2026

Güncel [resmî kart](https://huggingface.co/Qwen/Qwen3.5-9B) Qwen3.5-9B'yi 9B parametreli, 262.144 native context'li, görüntü kodlayıcısı olan hibrit bir model olarak tanımlıyor: 32 katman, her dört katmanda üç Gated DeltaNet bloğu ve bir Gated Attention bloğu; dikkat katmanlarında 4 KV başlığı ve 256 boyutlu başlık kullanıyor. Kart ayrıca 201 dil/diyalekt desteği ve çok dilli toplu benchmarklar bildiriyor; bu, Türkçe özel başarım veya 8 GB çalışma garantisi değildir.

Yalnızca klasik dikkat katmanlarının BF16 K/V önbelleğini hesaplarsak, 8 dikkat katmanı × 4 KV başlığı × 256 boyut × K/V × 2 bayt × 128k token ≈ **4 GiB**; 256k'da yaklaşık **8 GiB** eder. Bu mimari bilgiden türetilmiş alt bileşen hesabıdır; DeltaNet durumları, görüntü kodlayıcı, model ağırlıkları, geçici tensörler, CUDA/çalıştırma alanı ve bellek parçalanması dahil değildir. Dolayısıyla hibrit katmanlar Mistral NeMo'nun 40 tam dikkat katmanına kıyasla uzun bağlam belleği için umut verici olsa da 9B modelin 8 GB kartta 128k çalışacağı veya QLoRA ile eğitileceği sonucu çıkmaz. KV quantization/offload ya da framework optimizasyonları ayrıca uygulanıp ölçülmelidir.

Bu nedenle Qwen3.5-9B'yi 12B Mistral NeMo'ya karşı **aday** olarak tutalım; fakat ilk Kaggle 8-GB-eşdeğer yükleme denemesi OOM ile, modelin quantization dönüşümü sırasında durdu. Ölçümde T4'ün 14,56 GiB belleğine 7,14 GiB PyTorch allocator sınırı koyuldu; yaklaşık 7,23 GiB toplam GPU kullanımı sırasında ek 24 MiB istek başarısız oldu. Bu, bu model/yükleme yolunun 8 GB hedefte uygun olmadığını gösteren negatif bulgudur; gerçek RTX 4060 ölçümü, iki GPU'ya dağıtım veya CPU offload testi değildir. Modelin gerçek Türkçe başarımı hakkında da sonuç vermez. Vendor benchmarkları ve native context etiketi bu kontrollü karşılaştırmanın yerini tutmaz. [Deney raporu](reports/kaggle-qwen35-9b-qlora-8gicap-20261207.json).

Bu yayımlanmış kart özellikleri Umay için performans kanıtı değildir. Adayları aynı Türkçe/İngilizce gizli belge ve muhakeme testinde, lisansları ve tokenizerları korunarak ölç; karar için yalnızca yayımlanmış genel benchmarklara dayanma. 8 GB hedef cihazda 12B ağırlık ve 128k KV/aktivasyon alanının birlikte sığacağı henüz kanıtlanmış değil.

## Tokenizer ile temel model uyumu

Tokenizer, modelin sözcük embedding'leri ve çıktı sözlüğüyle birlikte öğrenilir. Bu nedenle temel modeli QLoRA ile uyarlarken kendi tokenizer'ını koru; BPE/Unigram/WordPiece pilotu tek başına seçilen tokenizer'ı hazır modelin üstüne takmaya yetmez. Hugging Face'in `resize_token_embeddings` yöntemi yalnızca yeni sözlük boyutuna embedding ekler ve bunları başlatır; eski tokenların bilgisini yeni tokenlara kendiliğinden aktarmıyor. [Transformers model API](https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings)

Özel tokenizer'ı hazır temel modelle kullanmayı ayrıca araştırmak istersek üç farklı kapsamı ayıralım:

1. **Sözlük ekleme:** Temel tokenizer'ı koruyup Türkçe için yeni bir alt küme ekle; embedding'leri başlatıp bu katmanları ve ardından modeli devam eğitimiyle uyarla. 2026 tarihli bir çalışma, pretrained BPE merge'lerini yeni veride sürdürmenin eklenen sözlükte kullanılmayan öğe sorununu azaltabildiğini bildiriyor; bu sonuç Umay'da ölçülmüş değil. [Teaching Old Tokenizers New Words](https://aclanthology.org/2026.findings-eacl.341/)
2. **Tam tokenizer aktarımı:** Yeni tokenlara eski embedding bilgisini eşleme/başlatma yöntemleri gerekir. Vocabulary transfer ve ZeTT çalışmaları bunun mümkün olabildiğini araştırıyor; bunlar normal QLoRA'ya ek, ayrı bir araştırma ve devam eğitimi aşamasıdır. [Vocabulary transfer](https://doi.org/10.1016/j.artint.2023.103860), [Zero-Shot Tokenizer Transfer](https://proceedings.neurips.cc/paper_files/paper/2024/file/532ce4fcf853023c4cf2ac38cbc5d002-Paper-Conference.pdf)
3. **Sıfırdan ön eğitim:** Seçilen tokenizer başlangıçtan itibaren modelin sözlüğü ve embedding'leri olur; tokenizer'ları aynı veri/hesap bütçesinde karşılaştırma hedefimizle doğrudan uyumludur, ancak gereken token ve GPU bütçesi QLoRA uyarlamasından çok daha büyüktür.

Bu yüzden kısa vadede tokenizer adaylarını eşit token bütçeli küçük dil modeli ve ayrı Türkçe görev testiyle karşılaştır; sohbet edilebilir ilk prototip için temel modelin tokenizer'ını kullan. Özel tokenizer ancak aktarım veya sıfırdan eğitim yolu gerçek görevlerde kanıtlanırsa Umay ağırlıklarına bağlanmalı.

## Önerilen eğitim aşamaları

1. **Temel model ve ölçüm tabanı:** Lisans, Türkçe/İngilizce kalite, tokenizer, 128k desteği ve çıkarım maliyetini doğrula. Aynı gizli test kümesinde temel modeli ölç; bu ölçüm olmadan “daha zeki” iddiası kurma.
2. **Veri eleme ve karışım:** Her örneğe kaynak, lisans, dil, tür, tekrar kimliği ve kalite işaretlerini bağla. Ham web metnini, bilgi metnini, talimat örneklerini, kodu ve doğrulanabilir muhakeme görevlerini ayrı tut. Küçük vekil model veya sabit bütçeli pilotla alan oranlarını karşılaştır. DoReMi, vekil modelle alan ağırlıkları aramanın daha büyük model için veri karışımı seçmeye yardım edebileceğini gösteriyor; oranları Umay için yeniden ölçmek gerekir. [DoReMi](https://arxiv.org/abs/2305.10429)
3. **QLoRA ile gözetimli uyarlama:** Hazır temel modelin kendi tokenizer'ını kullan. Türkçe talimat izleme, açıklama/özetleme, belge alanı çıkarımı, kaynak gösterme, belirsizliği belirtme, İngilizce ve iki dilli görevleri ölçülebilir verilerle çalış. Temizlik, çeşitlilik ve cevap doğruluğu örnek sayısından önce gelir. LIMA, küçük ve dikkatle seçilmiş talimat kümesinin biçim ve talimat izleme öğretebildiğini gösterir; az SFT verisinin temel bilgiyi baştan oluşturduğu anlamına gelmez. [LIMA](https://arxiv.org/abs/2305.11206)
4. **Doğrulanabilir muhakeme:** Matematik, muhasebe ve sayısal belge görevlerinde cevabı bağımsız kodla/kuralla denetlenebilen örnekleri tercih et. STaR yaklaşımı yalnızca doğru sonuca ulaşan üretilmiş gerekçeleri eğitime alır; kendi ürettiği, doğrulanmamış açıklamaları doğru sayma. Süreç denetimi ara adımları da etiketleyebilir ve MATH deneylerinde sonuç denetiminden iyi çıkmıştır; Türkçe belge görevlerinde ayrıca sınanmalıdır. [STaR](https://arxiv.org/abs/2203.14465), [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)
5. **Tercih eğitimi yalnızca gerekirse:** SFT sonrası ölçümlerde üslup/tercih sorunu görülürse, insanlarca karşılaştırılmış cevap çiftleriyle DPO gibi ayrı bir aşama denenebilir. Doğruluk verisi ve testler olmadan tercih optimizasyonu başlatmak, modeli daha hoş ama yanlış yanıtlara itebilir.
6. **Ablasyon ve seçim:** Aynı temel model, sabit eğitim tokenı/hesap bütçesi ve aynı veri bölmeleriyle; veri karışımı, SFT, doğrulanmış muhakeme ve tokenizer farklarını ayrı karşılaştır. Eğitim/validation/test ayrımını kaynak bazında koru; son kararı daha önce incelenmemiş testte ver.

## 128k bağlam kararı

128k bağlamı olan temel model seçmek, 128k örneklerle QLoRA eğitiminin sığdığı anlamına gelmez. Colab G4'te yaklaşık 95 GiB GPU ve 176,88 GiB sistem RAM'i ile yapılan testte Mistral NeMo 12B, sentetik tam-token kayıp ve offload düzeninde 4k–64k tek adımları tamamladı; 64k adımı 144,28 saniye sürdü ve sonrasında yalnızca 5,16 GiB host RAM'i boştu. Aynı düzen 128k'da MLP ileri geçişinde OOM verdi. Bu nedenle Umay'ın hedef bağlamı 128k olarak korumak, tüm eğitim örneklerini 128k dizilere çıkarmaktan ayrı karardır. Öncelikli yol: lisansı, dili ve kaliteyi onaylanmış doğal 128k temel modeli kısa dizilerle uyarlamak; sonra adaptör sonrası 128k belge bulma/özetleme görevlerini ölçmek. Tam 128k eğitim ayrı bellek çalışmasıdır. Adapter sonrası native 128k becerisi ölçülene kadar bunu Umay vaadi olarak yazma. [GPU ölçümleri ve bellek hesabı](GPU-ORTAMI.md#128k-qlora-eğitim-belleği-ve-uygulanabilir-yol); [sentetik uzunluk probe raporu](reports/qlora-12b-full-token-lengths-20261207.json).

LongLoRA, yerel seyrek dikkat ve eğitim sırasında embedding/normalizasyon katmanlarını uyarlamayla uzun bağlam genişletme maliyetini azaltmayı araştırıyor. Bu, L4'teki bellek sınırını ortadan kaldırmaz; temel modelin bağlamı kısa ise ve uzun bağlam görevlerde gerekirse küçük pilot olabilir. Öncelik doğal 128k destekli temel modeli değerlendirmek ve 4k'dan başlayıp 128k'ya çıkan belge bulma/özetleme görevlerini ölçmektir. [LongLoRA](https://arxiv.org/abs/2309.12307)

## 128k eğitim için yeni bellek azaltma yolu

Hugging Face TRL'nin 2026 uzun bağlam eğitim kılavuzu, VRAM tepesinin QLoRA ağırlıklarından önce **tüm dizi × sözlük boyutundaki logits/loss** matrisinden gelebileceğini gösteriyor. Kılavuz, 256 satırlık parçalara bölünmüş çapraz entropi kaybının 4B Qwen3 deneyinde tek GPU'da belleğe sığan uzunluğu 32k'dan 160k'ya çıkardığını; gradient checkpointing ile katman giriş aktivasyonlarını CPU RAM'e aktarmanın aynı örneği 256k'ya uzattığını bildiriyor. Bu offload denemesinin tepe belleği 48,8 GB; örnek 80 GB kartla anlatılıyor. Dolayısıyla bu sonuç, 12B/128k'nın L4 veya 8 GB RTX 4060 üzerinde çalışacağını göstermiyor; farklı model/QLoRA ayarlarıyla gerçek donanım testi gerekli. GPU–RAM aktarımı hız bedeli getiriyor. [TRL'nin teknik kılavuzu](https://github.com/huggingface/trl/blob/main/docs/source/long_context_training.md)

Bu Umay için umut verici bir **ölçülebilir deney hipotezi**, 12B/128k'nin çalışacağına dair kanıt değil: sonuçlar Qwen3-4B üzerindeki belirli eğitim düzenine ait ve raporlanan 48,8 GB tepe, 8 GB sınırından çok yüksek. G4'te model ve QLoRA yükü, 128k tam-token kaybı, CPU offload, adım süresi ve RAM kullanımını birlikte ölçmek gerekir. Mevcut L4 4k adımı bu bileşenleri veya 128k'yı test etmedi. Bu deney başarılı olmazsa 128k bağlam desteği çıkarımda korunabilir; 128k dizilerde eğitim ayrı hedef olarak kalır.

### A100'de parça MLP ve host RAM sınırı — 7 Aralık 2026

Colab'da doğrulanan A100-SXM4-80GB üzerinde aynı sabitlenmiş Mistral NeMo 12B checkpoint'i 2k tokenlık sentetik QLoRA adımını tamamladı. Sonraki 128k tam-token denemesinde her MLP'nin 512-token dilimlerle checkpoint edilmesi, tam-token kaybın 128'lik logits parçalarında hesaplanması ve Transformers katman aktivasyonlarının CPU'ya offload edilmesi birlikte kullanıldı. Host RAM 166,7/167,1 GiB'ye geldiğinde, modelin tam ileri geçişi sırasında runtime'ı resetledik; loss, geri yayılım veya optimizer adımı alınmadı. GPU paneli o anda 47,6/80 GiB gösteriyordu, fakat bu gerçek tepe sayacı değildi. [A100 probe raporu](reports/qlora-12b-a100-chunked-mlp-128k-20261207.json).

CPU offload VRAM baskısını host belleğe aktarır. Transformers dokümanı checkpoint başına yaklaşık `katman × dizi × hidden × bayt` aktivasyonun host belleğe taşınacağını ve kopyaların adımı yavaşlatacağını açıklar. Bu denemede hangi pinned tensorların RAM artışına ne kadar katkı verdiği profillenmedi; yine de aynı konfigürasyon host kapasitesine çok yaklaştığı için tekrarlanmamalı.

Sıradaki araştırma adayı **Sequential Chunk-wise Optimization (SeCO)**: ACL Findings 2025 çalışması uzun girdiyi parçalara ayırıp her seferinde yalnızca bir parçanın hesap grafiğini tutuyor; makale exact gradient'i 8B LoRA'yı tek RTX 3090 üzerinde 16k'ya çıkaran bir deneyle bildiriyor. Yazarlar SeCO'nun bellek avantajına rağmen yeniden hesaplama nedeniyle uzun dizilerde yavaşlayabildiğini belirtiyor. **SpaCO** bu süreyi azaltmak için seyrek gradyan geçişi kullanıyor; bunun davranışı exact-gradient SeCO'dan farklı ve tahmin varyansı/uyum ayrıca ölçülmeli. Bu sonuçlar 12B/128k için kanıt değil. Yazarların [referans deposu](https://github.com/wenhaoli-xmu/seco) `SecoCache` ve modele özel `kv_cache=` arayüzü kullanıyor, ayrıca ayrı `lm-corpus` paketini kurduruyor; standart Transformers/Mistral için tak-çalıştır değil. GitHub kök dosya listesinde lisans dosyası görünmediği için kodu kopyalamadan/kurmadan önce lisans ve güvenlik incelemesi gerekir. Uygun kullanım koşulları doğrulanırsa önce toy-model gradyan eşitliği, sonra aynı checkpoint'te kademeli ölçüm yapılmalı. [SeCO/SpaCO makalesi](https://aclanthology.org/2025.findings-acl.138/).

**ChunkFlow** da 2025 ICML/PMLR'de yayımlanmış bir chunk/schedule yaklaşımıdır: kısa örnekleri birleştirip uzunları bölerek iş yükünü eşit parçalara ayırır ve özellikle değişken uzunluklu dağıtık/pipeline eğitiminde yük dengesini iyileştirir. Bildirilen 4,53× en iyi hızlanma Megatron-LM ile dağıtık karşılaştırmadır; tek Colab GPU'da veya 128k QLoRA'da beklenmemeli. Bu nedenle SeCO mevcut bellek sorusuna daha doğrudan araştırma adayı, ChunkFlow ise veri karışımının değişken dizi boyları için ileride değerlendirilecek planlama yöntemidir. [ChunkFlow, ICML 2025](https://proceedings.mlr.press/v267/yuan25m.html).

Önemli ayrım: **128k bağlamda çıkarım ve belge okuma** için modelin 128k pozisyonlarda çalışması yeterlidir; 128k uzunlukta her eğitim örneğine tam-token gradyan vermek zorunlu değildir. Eğitim zamanı ve veri onayları bunu destekleyene kadar kısa örneklerle QLoRA, ardından 128k uzunlukta gerçek belge bulma/özetleme değerlendirmesi daha verimli yoldur.

## Mimari araştırma kararları

- İlk modelde standart Transformer'ı koru. Katman paylaşımı/tekrarlı blok pilotu var, ancak henüz kalite artışını göstermiyor; ilk sürüm mimarisine alınmamalı.
- Yeni literatür, önceki fikrimize daha hedefli bir aday ekliyor: [Gated Recurrent Transformers](https://arxiv.org/abs/2608.15062) az sayıda ön/son katman arasına aynı çekirdek bloğu tekrarlı uygulatıp her turu kapıyla düzenliyor; [resmî kodu](https://github.com/Amr-Hegazy1/gated-recurrent-transformer) yayımlanmış. En küçük eşit-FLOP düzeni 1 ön + 1 paylaşımlı blok × 10 tur + 1 son katman ile 12 katmanlı GPT-2 Small'ı karşılaştırıyor. Makale 1024 tokenlık dizilerde, yaklaşık 9,8B eğitim tokenı boyunca ölçüm raporluyor. Bu hâlâ arXiv ön baskısı; Umay ölçeğinde, Türkçede veya 128k bağlamda kanıt değil.
- [Recurrent Transformer](https://arxiv.org/abs/2604.21215) ise yinelemeli katman belleği ve uzun dizilerde bellek trafiğini azaltmaya yönelik özel bir döşeme algoritması öneriyor; sonuçlar 150M/300M C4 ön eğitiminden. Özel algoritma, hazır eğitim altyapısının bu kazancı otomatik alacağı anlamına gelmez.
- Takip deneyi: mevcut küçük pilot koduna doğrudan yeni mimari eklemek yerine, önce izole bir 20–100M ön eğitim kıyası tasarla: standart 12 katman ve 3 tekrarlanan çekirdek + kapı/ön-son katman. Aynı veri, tokenizer, tohumlar ve ölçüm bölümleriyle hem yaklaşık eşit FLOP hem de eşit parametre bütçesini raporla; dil modeli BPB'sine ek olarak Türkçe biçimbilim görevlerini, adım süresini ve tepe belleği ölç. 128k bağlamı ayrıca test et; parametre paylaşımı tek başına KV önbelleğini veya uzun dizi dikkat maliyetini çözmez. İlk karar, bu küçük kıyas olmadan mimariyi Umay'a taşımamak.
- MoE, toplam parametre sayısını bellekten çıkarmaz: seçilmeyen uzman ağırlıkları da tutulmalı veya taşınmalıdır. Tek L4/8 GB hedefi ve sınırlı eğitim bütçesinde ilk sürüm için MoE, veri/kalite çalışmasından daha yüksek riskli.
- Yeni fikirleri küçük kontrollü pilotlarla sınamaya devam et; tek benchmark artışı veya sentetik veri sonucu genelleme kanıtı sayılmaz.

## Değerlendirme kapısı

Her eğitim aşamasını temel modele karşı aynı sabit testte ölç:

- Türkçe eklemeli biçimbilim, çekim/iyelik, yazım varyantları ve doğal diyalog;
- İngilizce ve Türkçe-İngilizce karışık komutlar;
- belge özeti, tablo/alan çıkarımı ve her alan için kaynak sayfası/parçası;
- doğrulanabilir aritmetik/muhasebe, eksik belgeyi fark etme ve belirsizliği belirtme;
- 128k'ya kadar artan uzun bağlamda bilgi bulma, çelişki çözme ve kaynak konumu;
- kritik yanlış çıkarım, halüsinasyon, dile göre başarı, gecikme ve tepe VRAM.

Hesaplama/tokenizer verimliliği görev doğruluğundan ayrı raporlanmalı. Tekrarlı model sorgusu bağımsız kontrol değildir; sayı/şema/kaynak doğrulaması model dışında yapılmalıdır.

## Açık sınırlamalar

FineWeb2'nin 203/203 shard'ı (70.466.784.085 bayt, 63.260.614 satır) indirildi ve sabit revizyonda SHA-256/Parquet taramasını `integrity_complete` ile geçti ([tam rapor](reports/fineweb2-full-audit-20261207.json)). Bu yalnızca dosya bütünlüğü ve yapısal taramadır: sınırlı örüntü taramasında 626.332 e-posta ve 278.181 Türkiye cep telefonu satırı sinyali bulundu; sinyaller doğrulanmış kişi verisi sayısı değildir ve örüntü grupları örtüşebilir. Bu nedenle kaynak karantinada kalmalı; kapsamlı mahremiyet, kaynak hakları, anlamsal kalite, satır düzeyinde tekrar ve benchmark sızıntısı denetimi tamamlanmış değildir. ODC-By kart beyanı, ham upstream web sayfalarının yeniden dağıtım hakkını tek başına kanıtlamaz. L4 sonuçları sentetik tek adım testidir; kalite, uzun koşu kararlılığı veya gerçek eğitim hızı değildir.
