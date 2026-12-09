# GPU ortamı ve eğitim deneyi

## Doğrulanan ortam

- Ubuntu WSL2; NVIDIA GeForce RTX 4060, 8.188 MiB toplam VRAM.
- Python 3.14.4; PyTorch 2.11.0+cu128; CUDA çalışma zamanı 12.8.
- `gpu_smoke.py` ile CUDA üzerinde küçük bir ileri yayılım, kayıp, geri yayılım ve optimizasyon adımı çalıştı; kayıp sonluydu ve ağırlık değişti. PyTorch tarafından ayrılan en yüksek bellek 18.319.360 bayttı; bu rakam dil modeli eğitimine ait değildir.
- BF16 desteği PyTorch tarafından `true` olarak bildirildi.
- Transformers 5.26.0, PEFT 0.22.0, Accelerate 1.16.0 ve bitsandbytes 0.50.2 ile aşağıdaki 4-bit LoRA deneyi çalıştırıldı.

## 9–12B sohbet modeli için bellek sınırı

6 Aralık 2026 ölçümünde kart 8.188 MiB toplam, 6.806 MiB boş VRAM gösterdi; WSL'de 7,7 GiB RAM ve 2 GiB takas vardı. Bu değerler arka plan süreçleriyle değişebilir. 9B ve 12B yoğun modellerin yalnızca BF16 ağırlıkları yaklaşık 18 GB ve 24 GB'dır; gradyan, optimizer ve ara aktivasyonlar dahil değildir. Tam ağırlık eğitimi bu kartta pratik seçenek değildir. 8 bit ağırlıkların yaklaşık 9–12 GB alt sınırı da VRAM'i aşar. 4 bit ham ağırlık alt sınırı yaklaşık 4,5–6 GB'dır; gerçek dosya ve çalışma belleği nicemleme metaverisi, katmanlar, bağlam/aktivasyonlar, adaptör ve CUDA çalışma alanıyla daha büyüktür. Aşağıda belgelenen 8 GiB allocator sınaması, bu yazılım/yükleme yolundaki 9B QLoRA model yüklemesinin 8 GiB sınırda OOM olduğunu gösteriyor; 12B için de uygunluk doğrulanmadı.

[GGUF](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) esas olarak çalıştırma/depolama formatıdır. [Hugging Face eğitim kılavuzundaki](https://huggingface.co/docs/transformers/main/quantization/finetune) 4 bit QLoRA, donmuş nicemlenmiş temel modele eğitilebilir adaptör ekler; GGUF dosyasının tüm ağırlıklarını eğitmiş olmaz. Uygun yol: lisansı ve kaliteyi onaylanan hazır modelin kendi tokenizer'ıyla kısa bağlamlı QLoRA denemesi, ardından adaptörü temel modelle çalıştırma veya uyumlu GGUF biçiminde yayımlama ve gerçek Türkçe belge görevlerinde karşılaştırma. Özel İye tokenizer'ını hazır modelin eğitimli embedding'leriyle doğrudan değiştirmek bu yolda çalışmaz. Sıfırdan 9–12B eğitim, mevcut küçük pilot korpus ve tek 4060 ile gerçekçi bir ilk sürüm yolu değildir.

12B Mistral NeMo'nun Colab L4 üzerindeki [8 GiB allocator sınaması](reports/qlora-12b-8gib-cap-20261208.md) model shard'larını yükledi, ancak 256-token bağlamda bile ileri eğitim adımına ulaşmadan OOM oldu: 7,93 GiB süreç kullanımı sırasında 2,50 GiB ek alan istedi. Bu gerçek 8 GiB kart değil, 22 GiB L4 üzerinde allocator simülasyonudur. Mevcut eğitim betiği için 8 GB RTX 4060 hedefi doğrulanmış değildir ve sığmıyor görünmektedir.

[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) Apache-2.0 lisanslı, 9B dil modeli olan ve 262k native bağlam bildiren **adaydır**; seçilmiş Umay temeli değildir. Önce modelin Türkçe belge kalitesi, tokenizerı, 4 bit çıkarım hızı ve gerçek QLoRA bellek sınırı ölçülecek. Hazır temel ağırlıkların lisansı Mistizik'in özel lisansıyla değiştirilemez. GGUF biçimindeki çıkarım ve 4 bit QLoRA eğitimi ayrı deneyler olarak raporlanmalı. Karşılaştırmadaki diğer adaylar ve upstream-lisansa ilişkin riskler [eğitim stratejisinde](EGITIM-STRATEJISI.md#temel-model-adayları--karşılaştırma-gerekir-seçim-yapılmadı) belgelenmiştir.

## Qwen3.5-9B QLoRA için 8 GiB sınır denemesi — 7 Aralık 2026

Kaggle T4×2 oturumunda yalnızca GPU0 (14,56 GiB) kullanıldı; PyTorch allocator tam 8,00 GiB'e sınırlandı. `Qwen/Qwen3.5-9B-Base` modelinin `68c46c4b3498877f3ef123c856ecfde50c39f404` revizyonu NF4 double quant ve BF16 compute ile yüklenirken OOM oluştu. 3,79 GiB ek tahsis isteğinde süreç yaklaşık 7,33 GiB kullanımdaydı; PyTorch 7,12 GiB ayırmış, 96,74 MiB rezerve ama boş alan kalmıştı. Model yüklemesi ve LoRA kurulumu tamamlanmadı; ileri/geri yayılım veya optimizer adımı çalışmadı. [Ölçüm raporu](reports/kaggle-qwen35-9b-qlora-8gicap-20261207.json).

Bu, 14,56 GiB T4 üzerindeki 8 GiB allocator simülasyonudur; gerçek RTX 4060 deneyi değildir. Bu yazılım/yükleme yolunda 9B modelin 8 GiB sınırda sığmadığını gösterir; başka yükleyici, offload, çoklu GPU, farklı model ve daha yüksek VRAM hakkında hüküm vermez. Kaggle oturumu test sonrasında durduruldu ve arayüzde kapalı olduğu doğrulandı.

Sabit [9B Base revizyonunun](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404) dört SafeTensors başlığını okuyarak metin ağırlıkları için iyimser bir alt tahmin hesapladık. BF16 embedding ve çıkış matrisi birlikte 3,79 GiB. Görüntü kulesi dışarıda tutulup diğer iki boyutlu ağırlıklar ham 4 bit sayılınca toplam **7,13 GiB** oluyor. Ölçekler, çalışma alanı, KV önbelleği ve eğitim belleği bu sayıya dahil değil. Önceden NF4'e çevirme yükleme sırasındaki dönüşüm maliyetini kaldırabilir. Yerleşik bellek hâlâ 4060'la ölçülmeli.

## Qwen3.5-4B QLoRA için 8 GiB sınır denemesi — 7 Aralık 2026

Aynı 14,56 GiB T4'te PyTorch allocator 8 GiB'e sınırlandı; `Qwen/Qwen3.5-4B-Base` bitsandbytes NF4/double-quant, BF16 compute, batch 1, rank-4 LoRA ve gradient checkpointing ile yüklendi. Tam-logit kaybı yerine 16 pozisyonluk vocab-logit parçalarıyla tek sentetik optimizer adımı 2.560 tokenda 47,43 saniyede tamamlandı; örneklenen süreç tepe tahsisi 7,27 GiB ve rezervasyonu 7,98 GiB oldu. 3.072 ve 4.096 token OOM verdi. [Ölçüm](reports/kaggle-qwen35-4b-qlora-8gicap-20261207.json).

8 Aralık'ta aynı pinned Qwen3.5-4B revizyonuyla 2.048-token tam-logit loss yolu 7,75 GiB allocator sınırında ileri geçişte 72 MiB ek alan isteyip OOM verdi (tepe tahsis/rezervasyon 7,64/7,74 GiB). Sonra dil-modeli loss'u 16-token vocab-logit parçalarına ayıran ve her parçayı checkpoint eden yöntemle tek sentetik ileri/geri/optimizer adımı geçti: 28,21 saniye, tepe tahsis/rezervasyon 6,12/6,54 GiB, 2.129.920 eğitilebilir parametre. [Ölçüm ve sınırlar](reports/kaggle-qwen35-4b-qlora-chunked-loss-7.75gib-20261208.json). Bu, 4B modelde 2k dizili kısa sentetik QLoRA adımının parçalı loss ile sınır simülasyonunda geçebildiğini gösterir; uzun SFT koşusu, 9–12B hedefi, 128k eğitim, kalite veya gerçek 8 GB kartta çalışma kanıtı değildir.

8 Aralık'taki pinned revision denemesinde standart tam-logit loss yoluyla tek sentetik adım 128 tokenda 7,75 GiB allocator sınırında geçti; 256 token forward aşamasında OOM oldu. Bu ayrı loss uygulamasıdır; önceki parça-loss sonucu ile çelişmez. Ayrıntılar ve yeniden üretim kodu [raporda](reports/kaggle-qwen35-4b-qlora-pinned-7.75gib-20261208.json).

Bu ölçümlerin tümü 14,56 GiB T4 üzerinde allocator sınırını simüle eder; gerçek 8 GB RTX 4060 çalıştırması değildir. 7 Aralık'taki 2.560-token koşusunda revision dinamik alınmış, 8 Aralık 128-token tam-logit koşusunda tüm tokenlar loss'a katılmıştır. Yeni 2.048-token parçalı-loss deneyi revision'ı sabitler ve padsiz sentetik metin kullanır; yine tek optimizer adımıdır. Bu sonuçlar 4B tam SFT, uzun eğitim kararlılığı/throughput'u, Türkçe kalitesi, 9–12B ya da 128k desteğini kanıtlamaz. Kaggle GPU oturumu durdurulmuştur.

## Qwen3.5-4B sentetik çok turlu sohbet QLoRA pilotu — 8 Aralık 2026

Kaggle T4×2 oturumunda yalnızca GPU0 kullanılarak sabit `Qwen/Qwen3.5-4B-Base` revizyonu ve `3nesdeniz/turkish-daily-dialogues-5k` sabit veri revizyonuyla 32 train, 32 eval örneği üzerinde dört optimizer adımı tamamlandı. 2.048 token üst sınırı ve 7,75 GiB PyTorch allocator sınırı kullanıldı; tek örnek ve parça-loss yolu tepe tahsis/rezervasyonda 4,33/5,40 GiB gösterdi. 755 held-out assistant token üzerindeki loss 3,1751'den 3,0632'ye düştü; koşu 85,6 saniye sürdü. [Tam sonuç](reports/kaggle-qwen35-4b-daily-dialogues-pilot-20261208.json).

Bu koşudan önce prefix eşitliği doğrulaması takılmıştı: Qwen 3.5 şablonu `<think>` bölümünü konuşmadaki son user mesajının konumuna göre geçmiş assistant mesajlarına farklı uygular. Çözüm, tam render edilmiş şablondaki assistant karakter aralıklarını tokenizer offset'leriyle eşlemek oldu; sabit 4B tokenizerla 3.950 train ve 525 eval kaydının tamamı hata vermeden kodlandı. Birim testleri, Türkçe tokenizer geçişi ve Kaggle GPU koşusu geçti.

Bu sonuç yalnızca 4 adımlık sentetik sohbet SFT uygulanabilirlik kanıtıdır. 7,75 GiB sınırı 14,56 GiB T4 üzerinde simüle edildi; fiziksel 8 GiB RTX 4060 deneyi değildir. Aynı sentetik kaynaktaki kısa eval loss iyileşmesi sohbet kalitesi/genelleme, veri lisansı veya veri kalitesi onayı değildir; temel model ön-eğitimi, 12B ya da 128k eğitim değildir. Adapter yalnızca geçici Kaggle depolamasında kaldı; oturum durduruldu ve çıktı kamuya yayımlanmadı.

### Fiziksel RTX 4060: tek sentetik adım (9 Aralık 2026)

Qwen3.5-4B-Base (`1001bb4d826a52d1f399e183466143f4da7b741b`), [Umay koşucusu `18bfaaf`](https://github.com/mistizik/umay/commit/18bfaafbc12cefe9001d2f77c439015e7fabeff7) ve Transformers 5.26.0 ile çevrimdışı tek adım tamamlandı (153,4 sn, model yükleme dahil). Eğitim girdisi 29, değerlendirme girdisi 30 token (128 yalnız tavan); ikisi de sentetik, her birinde 13 denetimli token var. 6,50 GiB PyTorch kota ayarında tepe kullanım 4,191 GiB ayrılmış / 5,408 GiB rezerve; örneklenen cihaz geneli tepe 7.139 MiB. 128 adaptör tensörü sonlu, 64 LoRA-B tensörünün tamamı sıfırdan farklı. Bu sonuç uzun bağlama sığmayı, gerçek veriyle eğitimi veya sohbet kalitesini doğrulamaz. Ağırlıklar, adaptör ve rapor yerel kaldı.

### Özel stok-kartı pilotu ve geliştirme kıyası (9 Aralık 2026)

[Özel pilot koşucusu `ba94b36`](https://github.com/mistizik/umay/commit/ba94b36b32a674776567ebc4953a44315cc605d6), fiziksel RTX 4060 üzerinde çevrimdışı dört QLoRA optimizer adımı tamamladı (6,0 GiB sınır; PyTorch tepe rezerv 5,430 GiB). Aynı 16 doğrulama örneğinde 145 asistan tokenı üzerinden CE 2,8043’ten 2,3936’ya indi. Ayrı 48 geliştirme örneğinde sıkı eşleşme: taban 21/48, adaptör 24/48; üç kazanım, gerileme yok. Türkçe eksik bilgi 4/11→6/11, İngilizce kalan stok 1/5→2/5, Türkçe kalan stok 0/11 kaldı. Bu geliştirme ölçümü kör test veya genel sohbet kalitesi kanıtı değildir. Veriler, adaptör ve ham sonuçlar yerel kaldı.

## 128k çıkarım için 8 GiB sınır denemesi — 7 Aralık 2026

Kaggle T4 üzerinde Qwen3.5-4B-Base'ın sabitlenmiş 4-bit NF4/BF16 checkpoint'iyle, PyTorch allocator 8 GiB'e ayarlanıp sentetik 131.072-token girişte cache'li forward denendi. Tek parça prefill 2 GiB ek alan isteğinde OOM oldu; 4.096-token bloklarla prefill de 512 MiB isteğinde OOM oldu. Aynı blok boyuyla `DynamicCache(offloading=True)` kullanılması da OOM'u önlemedi (512 MiB istek, 16,79 sn); bu koşuda offload'un etkin çalıştığı ayrıca doğrulanmadı. Ayrıntılar [raporda](reports/kaggle-qwen35-4b-inference-128k-8gicap-20261207.json). Bu 14,56 GiB T4'te simüle edilmiş bir inference sınırıdır; gerçek 8 GB kart, 12B model ya da eğitim deneyi değildir. 2.560-token QLoRA adımının geçmesi 128k bağlamı doğrulamaz. Kaggle oturumu durduruldu.

## Mistral NeMo 12B bağlam ve BF16 eğitimi

[Mistral NeMo Instruct 12B](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407) Apache-2.0 lisanslı, 128k bağlamda eğitilmiş bir adaydır; Mistral'ın güncel dokümanı modeli deprecated olarak işaretleyip yeni entegrasyonlar için 8B modelini önerir. Kartın yayınladığı çok dilli benchmark listesinde Türkçe yoktur. Bu nedenle tam 12B tercihi, Türkçe belge kalitesinin güçlü olduğu varsayımı değildir.

Model yapılandırmasında 40 katman, katman başına 8 KV başlığı ve 128 boyutlu başlık bulunur. Tek istek, BF16 KV önbelleği için teorik bellek `token × katman × KV başlığı × başlık boyutu × K/V (2) × 2 bayt` ile hesaplanır:

| Bağlam | Yaklaşık BF16 KV önbelleği / tek dizi |
|---:|---:|
| 4k | 0,625 GiB |
| 8k | 1,25 GiB |
| 32k | 5 GiB |
| 128k | 20 GiB |
| 256k | 40 GiB |

Bunlara ağırlıklar, dikkat çalışma alanı, tokenizer, CUDA ve eğitim aktivasyonları dahil değildir. 256k, modelin belgelenen 128k eğitim bağlamını da aşar. Bu kartta 256k çıkarım/eğitim hedefi gerçekçi değil; bağlamı görev testlerinde ihtiyaç kadar seçip ölçmek gerekir. Düşük bit KV önbelleği sayıyı azaltır, fakat 4-bit KV 256k'da bile yaklaşık 10 GiB teorik alır ve kalite/uygulama desteği ayrıca doğrulanmalıdır.

### 12B + 128k bağlam, 8 GiB hedefinin dışında

Mistral model kartındaki 40 katman, 8 KV başlığı ve 128 başlık boyutuyla 128k dizinin KV önbelleği BF16'da yaklaşık 20 GiB, FP8'de yaklaşık 10 GiB, ideal 4-bit paketlemede yaklaşık 5 GiB'dır. 12B parametrenin yalnızca 4-bit ham ağırlık alt sınırı `12e9 × 0,5 / 2^30 ≈ 5,59 GiB` eder; kuantizasyon ölçekleri, embedding/output katmanı düzeni ve çalışma belleği bu sayıyı artırır. Dolayısıyla 4-bit ağırlık + ideal 4-bit KV bile 8 GiB'ı aşar; FP8 KV zaten ağırlıklar eklenmeden 8 GiB'dan büyüktür. Bu, CPU offload kullanmayan tek-GPU yerleşimi için teorik bütçedir; offload daha fazla sistem RAM'iyle mümkün olabilir ama 8 GB kartın gerçek uzun-bağlam performansını kanıtlamaz.

Gerçek koşular aynı ayrımı destekliyor: sabit 12B QLoRA yolumuz 8 GiB allocator sınırında 256 tokenlık adımda OOM verdi ([ölçüm](reports/qlora-12b-8gib-cap-20261208.md)); L4'te 2.048 tokenlık pilot 13,159 GiB tepe VRAM kullandı. Adaptörlü L4 inference'da FP8 KV ile 40.960 sentetik token geçti, 49.152 ve üzeri OOM oldu ([ölçüm](reports/umay-12b-l4-inference-context-20261208.json)). Bunlar farklı iş yükleridir; birlikte 12B + 128k + 8 GiB kombinasyonunu doğrulamıyor.

**Karar:** 12B adaptörü mevcutken 8 GiB'da 128k bağlamı şu an için desteklenen hedef sayma. 12B eğitimi için L4 benzeri daha büyük VRAM'de kısa dizili QLoRA yolunu, 128k inference içinse ayrı daha yüksek-VRAM/host-offload ölçümünü kullan; RTX 4060 üzerinde 12B ile 128k'yı birlikte vaat etme. 8 GiB'de bu şartlar değişmezse daha küçük bir temel model ayrı benchmarkla seçilmelidir.

### 128k QLoRA eğitim belleği ve uygulanabilir yol

Mistral NeMo Instruct 12B'nin yapılandırması 40 katman, 5.120 gizli boyut ve `max_position_embeddings=131072` bildiriyor ([model yapılandırması](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/blob/main/config.json)); Mistral dokümanı bağlamını 128k olarak veriyor. Bu, modeli 128k diziyle fine-tune etmenin zorunlu olduğu anlamına gelmez: 128k bağlamı önceden öğrenmiş bir temel model kısa dizi QLoRA ile uyarlanabilir, ancak adapter sonrası uzun bağlam davranışı ayrıca sınanmalıdır.

Bellek ölçeğini görmek için, 128k uzunlukta BF16 bir `[sequence, hidden]` tensörü `131.072 × 5.120 × 2` bayt, yani **1,25 GiB** eder. Her 40 katman sınırında buna benzer bir kontrol aktivasyonu tutulan basit checkpointleme hesabı yalnızca bu sınır tensörleri için **yaklaşık 50 GiB** verir; model ağırlıkları, attention ara belleği, LoRA ve CUDA belleği buna dahil değildir. Bu teorik ölçek hesabıdır, ölçülmüş gerçek tepe değildir. Gradient checkpointing bazı ara aktivasyonları atıp geri yayılımda yeniden hesaplayarak belleği azaltır, fakat dizi uzunluğunun maliyetini sıfırlamaz ([Transformers açıklaması](https://huggingface.co/docs/transformers/v5.13.0/grad_checkpointing)). Bu yüzden 128k tek-adım QLoRA'nın L4/22,5 GB veya RTX 4060/8 GB üzerinde standart tek-GPU yolda sığması beklenmemeli; mevcut 128-token deneyi bunu sınamıyor.

Uygulanabilir ölçüm yolu, doğal 128k bağlamı destekleyen sabitlenmiş bir temel modelde batch 1 QLoRA'yı 2k/4k/8k gibi kısa dizilerde başlatıp her uzunluk için VRAM, adım süresi ve kaybı kaydetmektir. Ardından adapter takılı model, ayrılmış uzun belge görevlerinde büyüyen bağlamlarda ve en son 128k'da değerlendirilmelidir. 128k çıkarımda Mistral NeMo'nun BF16 KV önbelleği tek dizi için yaklaşık 20 GiB'dır; 4-bit ağırlıklarla bile gerçek çalışma alanı ve KV tipi ölçülmeden L4 veya 8 GB yerel çalışma sözü verilemez.

BF16 modeli katmanlara ayırıp her parçayı bağımsız eğitip sonunda ağırlıkları birleştirmek, normal fine-tuning ile aynı sonucu vermez: her katmanın gradyanı bütün ileri geçiş ve kayıp üzerinden hesaplanır. Model/pipeline parallelism farklı cihazlara katmanları dağıtır; tek 4060'a ek VRAM kazandırmaz. CPU/NVMe offload mümkün yöntemdir ama veri aktarım ve hesap hızı maliyeti vardır. Gradient checkpointing aktivasyon belleğini düşürürken hesaplamayı tekrarlar, ağırlıkları/optimizer durumlarını yok etmez. Bu makinede QLoRA en makul ilk eğitim yoludur.

## Colab L4 kısa CUDA denemesi — 7 Aralık 2026

Colab Pro'daki L4 runtime'da PyTorch 2.14.1+cu130 ile CUDA görünürlüğü doğrulandı; `NVIDIA L4` üzerinde BF16 2048×2048 matris çarpımı sonlu sonuç verdi. Deneme PyTorch sayacında 44,1 MiB tepe ayrılmış bellek kullandı; cihaz 22.563 MiB VRAM olarak raporlandı. Bu yalnızca GPU/BF16 çalışma kontrolüdür; 12B QLoRA, uzun bağlam veya eğitim hızı denemesi değildir. Runtime kapatıldı; Colab kaynak panelinde aktif oturum 0 ve yaklaşık tüketim 0 CU/saat göründü.

## Colab L4 üzerinde 12B kısa bağlam QLoRA — 7 Aralık 2026

Sabitlenmiş Mistral NeMo 12B 4-bit checkpoint'iyle batch 1, rank 4 q/v LoRA ve gradient checkpointing kullanılarak, tekrarlanan sentetik Türkçe metin üzerinde birer optimizer adımı denendi. Python 3.13.16, PyTorch 2.14.1+cu130, Transformers 5.24.0, PEFT 0.22.0 ve bitsandbytes 0.50.2 kullanıldı. [Ham ölçüm raporu](reports/qlora-12b-l4-short-context-20261207.json) her uzunluk için kayıp, adım süresi, PyTorch belleği ve 0,25 saniyelik `nvidia-smi` örneklemesinden gözlenen tepeyi kaydeder.

2k adım 6,16 saniyede tamamlandı ve örneklenen VRAM tepesi 16.438 MiB oldu; 4k adım 12,19 saniyede tamamlandı ve 22.008 MiB gözlendi. 4k sonunda yalnızca 0,54 GiB boş VRAM kaldı; bu nedenle 4k tek adımda çalışsa da uzun eğitim için güvenli baş boşluğu değildir. Bu sonuç, 12B'nin L4'te pratik hızla eğitilebildiğini, 128k eğitimin sığdığını veya modelin iyi Türkçe öğrendiğini göstermez. Daha uzun diziler denenmedi.

Bu bulgu, doğal 128k bağlamlı hazır temel modeli kısa dizilerle QLoRA uyarlayıp adapter sonrası uzun bağlamı ayrı test etme yolunu destekler. 128k davranışının korunacağı henüz doğrulanmadı; gerçek veri, kayıp eğrisi, uzun koşu kararlılığı ve 128k belge görevleri açık işlerdir.

Kısa bağlamlı 12B QLoRA tekrar koşucusu [model deposuna taşındı](https://github.com/mistizik/umay/tree/5384adf85ba27d72052fcb8a9256b734678bc664#experimental-12b-training). CPU ön kontrolü, manifest ve split hash'lerini doğrular. Daha önce tamamlanan 5.000 örnekli eğitim Colab not defterinde çalıştı. Taşınan CLI ile CUDA eğitimi henüz tekrar edilmedi. Colab L4'te daha önceki 2.048 tokenlı tek eğitim adımı yaklaşık 16,4 GiB örneklenen VRAM tepesine ulaştı.

### 12B pilot adaptörüyle yerel CPU çıkarımı

625 adımlık 12B pilotun 160 LoRA tensörü llama.cpp `620d222` ile F32 GGUF'a çevrildi. Dönüşüm için sabit NF4 konfigürasyonunun yerel kopyasından yalnızca `quantization_config` alanı çıkarıldı. [Bartowski Q4_K_M tabanının](https://huggingface.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF/blob/a2dd64a0a76ea1bdb2bb6ab6fa5496b003c7c908/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf) 131.072 token kimliği ve sohbet şablonu adaptör arşiviyle bire bir eşleşti. Ağırlıklar yerel kaldı.

Intel i5-10210U'da dört CPU iş parçacığı ve 512 token bağlamla aynı iki istem adaptör ölçeği 0 ve 1 olarak üretildi. Medyan hız 0,99 token/sn, sunucunun tepe yerleşik belleği 7,32 GiB. İki Türkçe yanıt da 48 çıktı tokenı sınırında kesildi. İngilizce yanıtta iki sürüm de kaynakta belirtilmeyen iade koşulunu kesinleştirdi. Bu çalışma adaptörün kısa CPU çıkarımını doğrular. Türkçe veya İngilizce kalite artışı, 128k bağlam ve GPU eğitim uygunluğu açık.

Aynı adaptörle dört yeni sentetik geliştirme isteminde iki sistem mesajı karşılaştırıldı. Her dilde bir eksik bilgi ve bir kesin iki satır koşulu vardı. İki sistem mesajı da dört istemin koşullarını karşıladı. Doğrudan yanıt ve kaynakta olmayan bilgiyi açıkça belirtme talimatını taşıyan yeni mesaj, toplamda 413 yerine 389 giriş ve 101 yerine 70 çıktı tokenı kullandı. Türkçe çıktı 69'dan 37'ye inerken İngilizce çıktı 32'den 33'e çıktı. Ölçüm CPU'da, aynı Q4_K_M ağırlıkları ve etkin LoRA ile, greedy üretimde 40 çıktı tokenı sınırında yapıldı. Yeni mesaj 12B sohbet başlatıcısının varsayılanı oldu. Dört örnek genel sohbet kalitesi veya gerçek belge güvenilirliği ölçümü değildir.

## Colab G4 üzerinde 128k QLoRA bellek denemesi — 7 Aralık 2026

Colab'da `NVIDIA RTX PRO 6000 Blackwell Server Edition` (94,97 GiB CUDA belleği) üzerinde aynı sabitlenmiş 12B 4-bit checkpoint, batch 1, rank 4 q/v LoRA ve gradient checkpointing ile 131.072 tokenlık sentetik bir geri yayılım denendi. Ölçüm Transformers 5.24.0, PEFT 0.22.0 ve bitsandbytes 0.50.2 kullandı. Deneme **OOM ile başarısız oldu**: 7 GiB daha ayırmak istediğinde 5,39 GiB boştu; `nvidia-smi` örneklemeli tepe 94.289 MiB idi. [Ham ölçüm](reports/qlora-12b-128k-rtxpro6000-20261207.json).

Bu özel probe yalnızca son konumun loss'unu kullanarak 128k bağlamın geri yayılımını sınadı; tam dizideki dil-modeli loss'u ve eğitim throughput'u ölçülmedi. CPU aktivasyon offload veya chunked loss etkin değildi ve yüklemede attention uygulaması açıkça sabitlenmemişti. Bu nedenle sonuç, 128k/12B'nin her düzenlemede olanaksız olduğunu göstermez; ancak yaklaşık 95 GiB GPU'da bile mevcut kurulumun yetmediğini kanıtlar. Colab'daki G4 bağlantısı test sonrasında açık kaldı ve kaynak panelinde yaklaşık 89,6/95,6 GB VRAM kullanımı gösterdi; devam etmeden önce saklı GPU belleği temizlenmeli veya runtime yenilenmelidir.

### 128k tam-token kayıp denemesi

Runtime temizliği sonrasında 131.072 tokenlık sentetik dizide SDPA, katman aktivasyonlarını CPU'ya offload etme ve 256-tokenlık vocabulary-logit kayıp parçaları denendi. Bu kez OOM, kayıp hesaplamasına gelmeden Mistral MLP'nin 4-bit matmul ileri geçişinde oluştu: 7 GiB tahsis istenirken yalnızca 553,88 MiB boştu; PyTorch 80,83 GiB ayrılmış, 12,94 GiB rezerve boş bellek bildiriyordu ([ham rapor](reports/qlora-12b-128k-rtxpro6000-full-token-20261207.json)). Dolayısıyla bu konfigürasyon 128k tam-token eğitim adımını doğrulamıyor. Önce checkpoint kancalarının gerçekten katmanlara uygulandığı kısa tanı ile doğrulanmalı; ardından tam-token kaybı kısa bağlamda kurulup, ancak gerçek MLP/dizi parçalaması değiştirilerek kademeli uzunluk testine geçilmeli. Aynı 128k kodunu tekrar çalıştırmak anlamlı değil.

### Tam-token kayıp ile artan dizi uzunluğu

Aktivasyon checkpoint offload ve 128-tokenlık loss parçalarıyla aynı modelde sentetik tam-token QLoRA adımları 4k, 8k, 16k, 32k ve 64k'da tamamlandı ([ölçümler](reports/qlora-12b-full-token-lengths-20261207.json)). Tepe PyTorch tahsisi 23,65 GiB'dan 52,79 GiB'a; adım süresi 1,62 saniyeden 144,28 saniyeye çıktı. 64k adımından sonra yalnızca 5,16 GiB sistem RAM'i boştu. Bu yüzden offload düzeniyle 128k'yı denemek, mevcut 176,88-GiB host bellekte çok yüksek riskli; 128k adımını da kanıtlamadık. Bu ölçümler sentetik ve tek adımlı olduğundan eğitim kalitesi göstermez. Öneri, doğal 128k bağlamlı uygun bir temel modeli daha kısa dizilerle uyarlamak ve 128k belge görevlerini adaptör sonrası ayrı ölçmektir; tam 128k dizilerle eğitim ayrı, daha verimli bir bellek planı gerektirir.

Bir sonraki karşılaştırmalı deneyde attention uygulamasını açıkça belirle; framework-model uyumluluğunu doğrulayarak gradient checkpoint aktivasyonlarını CPU'ya offload et ve tam-token loss'u parçalara böl. Hugging Face TRL'nin uzun-bağlam kılavuzu bu iki yöntemin belirli model/donanım düzenlerinde tek GPU belleğini düşürdüğünü bildiriyor; kılavuzdaki örnekler burada kullanılan G4 ve Mistral NeMo ile aynı değildir, bu yüzden Umay için sonuç ancak ölçümden sonra çıkarılabilir. Offload'un host RAM ve aktarım süresini de kaydet. [TRL uzun-bağlam eğitim kılavuzu](https://huggingface.co/docs/trl/main/long_context_training).

## 12B QLoRA donanım denemesi

6 Aralık'ta [Mistral NeMo Instruct 12B'nin sabitlenmiş 4-bit bitsandbytes checkpoint'i](https://huggingface.co/unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit/tree/a8e82a934394c6858f5ee545fa55e1e8cc67065f) RTX 4060'da yüklendi. Gerçek korpus kullanmadan, yapay Türkçe örneği 128 tokene kesilerek batch 1, rank 4 q/v LoRA ve gradient checkpointing ile **tek optimizer adımı tamamlandı**; loss sonluydu ve 2.457.600 adaptör parametresi değişti. Model yükleme dahil geçen toplam süre 225,12 saniyeydi; bu tek adımın saf eğitim süresi değildir.

PyTorch tepe ayrılmış/rezerve bellek sayaçları sırasıyla 12,36/13,77 GB raporladı; bunlar kartın toplam 8,59 GB kapasitesini aştığı için fiziksel VRAM ölçümü olarak geçerli değil. Çalışma sırasında gözlenen `nvidia-smi` kullanımı 7.881 MiB'ye kadar çıktı (bir anlık örnek; sürekli izlenen tepe değil). RAM'in taştığı da kanıtlanmadı: koşu sırasında boş RAM düşük görünürken MemAvailable birkaç GiB kaldı, `free` swap sayıları ile `/proc/swaps` tutarlı değildi; işlem bittikten sonra `/proc` yaklaşık 7,49 GiB kullanılabilir RAM ve 3,5 MiB swap kullanımı gösterdi. Uzun süreli bellek telemetrisi alınmadı. Sonuç: **bu yapılandırmada en az bir kısa adım çalıştı**, ancak VRAM baş boşluğu yok denecek kadar azdı; 128 tokende bile pratik hız veya uzun süreli kararlılık kanıtlanmadı. 256k bağlam bu deneyde denenmedi ve yukarıdaki KV/aktivasyon hesabıyla 8GB cihaz için uygun görünmüyor. Model instruct checkpoint olduğu için bu yalnızca kapasite smoke testidir; Umay'ın temel modeli ya da eğitim verisi kararı değildir.

Deneyi [yeniden çalıştıran betik](qlora_model_probe.py) ve [ham sayısal rapor](reports/qlora-12b-fit-20261206.json) kaynak özeti, donanım, paket sürümleri ve hataları kaydeder. Betiğin güncel sürümü sonraki koşuda `nvidia-smi` fiziksel VRAM kullanımını 250 ms aralıkla izler; eski rapordaki tek örnek tepe değildir. Harici 4-bit checkpoint araştırma önbelleğinde kalır, GitHub'a eklenmez.

Uzak ortam `$HOME/mistizik/ml-env` altında; PyTorch ve tokenizer bağımlılıkları proje altındaki ayrı dizinlere `.pth` ile bağlanmıştır. Sürücü WSL üzerinden sağlandığı için Linux içinde ayrı NVIDIA sürücüsü kurulmadı. Yalnızca `nvidia-smi` görülmesi PyTorch eğitimini doğrulamaz; gerçek GPU işlemi de denenmiştir.

## Uzak RTX 4060 erişim kontrolü — 7 Aralık 2026

Eşit-token tokenizer pilotunu yeniden çalıştırmak için yapılan ilk LAN kontrolünde eğitim bilgisayarı `192.168.1.29` üzerindeki SSH 22 ve 2222 portları kapalı/filtreli göründü. Daha sonraki kontrolde host ping'e yanıt verdi, TCP 22 ve 2222 açık bulundu. Aynı yerel anahtarla `ubuntu@192.168.1.29` ve `root@192.168.1.29` port 22 üzerinden bağlanırken anahtar doğrulaması reddedildi; `ubuntu@192.168.1.29:2222` SSH banner aşamasında zaman aşımına uğradı. Bu nedenle uzak komut çalıştırılmadı ve güncel GPU telemetrisi alınamadı. Önceki RTX 4060 smoke ölçümleri tarihli sonuçlardır; mevcut GPU boşta/aktif durumu bilinmiyor. Kullanıcının ayrıca paylaştığı veri sunucusu `192.168.1.23:22` farklı makinedir; onun kimlik bilgileri burada denenmedi.

7 Aralık'taki son salt okunur tekrarında varsayılan SSH kimlikleriyle ve kullanıcı tarafından sağlanan yerel Ed25519 anahtarını açıkça belirterek yapılan `ubuntu@192.168.1.29:22` denemeleri yine reddedildi (`Permission denied`); `:2222` banner aşamasında zaman aşımına uğradı. Bu kontroller hiçbir uzak komut çalıştırmadı ve sunucuda değişiklik yapmadı. Ayrı Colab A100 not defterinde üst çubuk `Connect A100` gösterdi, Runtime menüsündeki `Disconnect and delete runtime` devre dışıydı ve Manage sessions paneli `No active sessions` bildirdi; bu kontrolde çalışan Colab oturumu görünmüyordu.

7 Aralık'taki devam kontrolünde Colab üst çubuğu yine `Connect A100 High-RAM`, Kaggle ise `Draft Session off (run a cell to start)` gösterdi; iki bulut GPU oturumu da kapalıydı. Kullanıcı evdeki RTX 4060 bilgisayarını kapattığını bildirdi. Bu talimat doğrultusunda o makineye yeni bağlantı denenmedi; bu tarihten sonra uzak GPU telemetrisi alınmadı.

## 4-bit LoRA ortam testi

6 Aralık 2026'da `qlora_smoke.py`, Apache-2.0 lisanslı `Qwen/Qwen2.5-0.5B-Instruct` modelinin `7ae557604adf67be50417f59c2c2f167def9a775` sürümünde iki kısa, tarafımızdan yazılmış Türkçe metinle çalıştırıldı. NF4 4-bit temel model ve BF16 hesaplama kullanıldı; q/v katmanlarında rank 4 LoRA ile 270.336 parametre eğitilebilir durumdaydı. İki adımda kayıp sonluydu, adaptör ağırlıkları değişti ve safetensors dosyasındaki 96 tensör sonlu olarak doğrulandı. Adaptör ayrı bir işlemde yeniden yüklenip sonlu çıktı üretti. [Ham ölçüm raporu](reports/qlora-smoke-20261206.json) PyTorch'un ölçtüğü tepe ayrılmış belleği 1.019.067.392 bayt, tepe rezervasyonunu 1.052.770.304 bayt olarak kaydediyor. Bu rakamlar tüm GPU kullanımını göstermez ve uzun metin veya daha büyük model için geçerli değildir.

Tekrar çalıştırmak için yukarıdaki paketlerin bulunduğu CUDA ortamında, **henüz bulunmayan** bir çıktı dizini seçin:

```sh
~/mistizik/ml-env/bin/python qlora_smoke.py --output ~/mistizik/qlora-smoke-YENI
```

İlk çalıştırma model dosyalarını Hugging Face'ten indirir. Çıktı yerel adaptör ve ölçüm raporudur; kendi tokenizer'ını kullanan hazır model üzerindeki bir kurulum testidir. Umay 1.0 eğitimi, Su İyesi testi veya model kalitesi değerlendirmesi değildir. Yeni tokenizer mevcut modelin içine doğrudan takılamaz; embedding uyarlaması ve ek eğitim gerektirir.

## Özel tokenizer ile sıfırdan küçük eğitim testi

6 Aralık'ta, belirli hassas örüntülerden geçirilmiş `corpus-20261206T095248Z` kümesinin eğitim bölümüyle bir aday BPE tokenizer eğitildi. Aynı tokenizer ile GPT-2 mimarisinde 4 katmanlı, 256 gizli boyutlu, 5.240.320 parametreli bir model sıfırdan başlatıldı. Tek belge/batch, en fazla 128 token ve 20 eğitim adımı uygulandı; 924 eğitim belgesinden yalnızca sabit tohumla karıştırılan ilk 20'si kullanıldı. Bir doğrulama parçası sadece kaydedilen modelin yeniden yüklendiğinde aynı sonlu logits üretip üretmediğini kontrol etti; doğrulama kaybı veya kalite testi yapılmadı.

Eğitim sırasında kayıp ve gradyanlar sonlu, embedding ağırlıkları değişmişti. Model safetensors olarak kaydedildi, tokenizer dosyası kopyalanıp özeti kontrol edildi ve model yeniden yüklenince çıktılar eşleşti. [Özet raporda](reports/scratch-smoke-20261206.json) veri, kod, tokenizer, yapılandırma ve ağırlık özetleri bulunur. PyTorch eğitim tepesinde 131.087.872 bayt ayırdı; yeniden yükleme dahil tepe 133.395.456 bayttı. Diğer GPU bellek kullanımları bu sayıya dahil değildir. Deney bu küçük model, dizi uzunluğu ve batch ile sınırlıdır; daha büyük bir modelin 8 GB'a sığdığını veya yararlı Türkçe öğrendiğini göstermez. Ağırlıklar, tokenizer ve ham veri yerelde tutulur; lisans ve mahremiyet bakımından yayıma hazır oldukları varsayılmaz.

Mevcut CUDA ortamında, daha önce bulunmayan bir çıktı klasörüyle:

```sh
~/mistizik/ml-env/bin/python scratch_smoke.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --tokenizer data/tokenizer-deneyi/bpe.json --output data/scratch-smoke-yeni
```

Bu, özel tokenizer yolunun teknik çalışırlık testidir; BPE seçimi, Umay 1.0 eğitimi veya eğitim karşılaştırması değildir. Ön tarama kapsamlı anonimleştirme değildir; [veri sınırlamaları](reports/README.md) geçerlidir. Kayıtların tekrar üretilmesi için rapordaki tokenizer dosyası ve özeti korunmalıdır.

## 92 milyon parametreli kapasite testi

6 Aralık'ta gerçek veri veya tokenizer kullanmadan, rastgele tokenlarla 91.986.432 parametreli GPT-2 yapısında eğitim belleği ölçüldü. Her uzunluk ayrı süreçte, batch 1 ve aynı rastgele girdi üzerinde 3 tam AdamW adımıyla denendi. Yapı 12 katman, 768 gizli boyut, 12 attention başlığı ve 8.000 sözlük öğesi kullanır. Ağırlıklar ve AdamW durumları FP32, ileri yayılım BF16 autocast ile çalıştı. Kayıplar ve gradyanlar sonluydu, ağırlıklar değişti. Her sürecin PyTorch bellek ayırma limiti GPU toplamının %80'iyle sınırlandı; başlarken en az 6 GiB boş VRAM arandı.

| Token uzunluğu | PyTorch tepe ayrılmış | PyTorch tepe rezerve edilmiş | Rapor |
|---:|---:|---:|---|
| 256 | 1,74 GiB | 2,04 GiB | [256](reports/capacity-92m-256-20261206.json) |
| 512 | 1,74 GiB | 2,04 GiB | [512](reports/capacity-92m-512-20261206.json) |
| 1.024 | 2,16 GiB | 2,21 GiB | [1024](reports/capacity-92m-1024-20261206.json) |

Bu sayılar PyTorch süreç içi ölçümlerdir; CUDA/Windows görüntü sistemi ve diğer süreçlerin bütün VRAM kullanımını kapsamaz. Tekrarlı üç adım, yükleme/kaydetme, uzun süreli kararlılık, farklı veri, daha büyük batch, dağıtık çalışma veya daha büyük bir model hakkında güvence vermez. Kayıp ve süre rastgele tek girdiyle ölçüldüğünden model başarısı veya uzun koşu hızı olarak yorumlanmamalıdır. Bu model Umay mimarisi olarak seçilmiş değildir.

Tekrar çalıştırmak için her süreçte ayrı, henüz bulunmayan bir rapor adı kullanın:

```sh
~/mistizik/ml-env/bin/python capacity_smoke.py --seq-length 1024 --output data/capacity-yeni.json
```

## Kaydetme ve devam etme denemesi

Sentetik tokenlarla küçük bir GPT-2 modeli iki adım eğitildi; model, AdamW durumu, CPU/CUDA rastgele sayı durumları, sentetik batch'ler ve sonraki adım konumu yerel kontrol noktasına kaydedildi. Kesintisiz iki ek adımın ardından aynı kontrol noktası **aynı işlem içinde** yeniden yüklenip aynı iki adım tekrarlandı. Aynı makinede deterministik algoritmalar açıkken kayıplar, 53 model tensörü ve optimizer durumları birebir eşleşti. [Ölçüm raporu](reports/checkpoint-smoke-20261206.json) ham veri veya ağırlık içermez. Kontrol noktası kendi oluşturduğumuz yerel dosyadan `weights_only=True` ile okundu.

```sh
~/mistizik/ml-env/bin/python checkpoint_smoke.py --output data/checkpoint-deneyi-yeni
```

Bu kontrollü karşılaştırma gerçek bir işlem kesintisi veya disk yazımı yarıda kalması testi değildir; gerçek veri yükleyicisinin durumu, tokenizer eşleşmesi, öğrenme oranı zamanlayıcısı, çoklu GPU ve yazılım/donanım değişikliği denenmedi. Çıktı henüz üretim için dayanıklı bir eğitim sistemi değildir; özel checkpoint'leri güvenilmeyen kaynaklardan yüklemeyin. Eğitim kontrol noktaları model ve veriyle ilgili hassas bilgiler içerebilir ve otomatik yayımlanmaz.

## Ayrı süreçte yeniden başlatma denemesi

İkinci deneyde sentetik tokenlarla kesintisiz dört adımlı referans ayrı süreçte oluşturuldu. Başka bir süreç iki adımdan sonra model, optimizer, CPU/CUDA rastgelelik durumu ve sentetik batch/konumunu kontrol noktasına yazıp dosyayı eşitledi; ardından `os._exit(17)` ile kasıtlı olarak aniden sonlandı. Üçüncü, yeni süreç kontrol noktasını yükleyip iki adım daha çalıştırdı. Aynı RTX 4060 ve deterministik ayarlarda model tensörleri, optimizer durumu ve iki kayıp referansla birebir eşleşti. [Ölçüm raporu](reports/checkpoint-restart-20261206.json) yalnızca özet bilgileri içerir.

Yazma, aynı dizinde geçici dosyayı tamamlayıp `fsync` sonrası mevcut hedefin üzerine yazmayan hard link ile görünür hâle getirir. Birim testinde yazım hatası yapay olarak oluşturulduğunda tamamlanmış hedef oluşmadığı ve mevcut hedefin üzerine yazılmadığı kontrol edildi. Bu test Linux/WSL dosya sistemi üzerinde yapıldı; elektrik kesintisi, çekirdek çökmesi, farklı dosya sistemleri ve gerçek bir süreç öldürülmesi **yazma sırasında** denenmedi. Sentetik batch'ler dosyada tutulduğundan gerçek veri yükleyicisi, sampler, tokenizer ve scheduler durumlarının devamı da henüz doğrulanmadı.

```sh
~/mistizik/ml-env/bin/python checkpoint_restart.py --output data/checkpoint-restart-yeni
```

Umay'ın gerçek eğitim yönü için, tokenizer karşılaştırmasının daha büyük ve bağımsız verilerle tekrarı, veri kaynaklarının lisans/mahremiyet değerlendirmesi, temel model veya sıfırdan eğitim kararının kaynak maliyetleriyle ölçülmesi gerekir. 8 GB VRAM'e sığma tek başına kabul edilebilir hız veya doğruluk göstermez.

## Gerçek pilot metinleriyle süreçler arası devam testi

Önceki sentetik deneye ek olarak, gizlilik örüntülerinden geçirilmiş `corpus-20261206T095248Z` eğitim bölümünden sabit tohumla seçilen, BPE ile kayıpsız kodlanabilen sekiz gerçek pilot parçasıyla test yapıldı. BPE burada mevcut bir deney dosyasıdır; nihai tokenizer seçimi değildir. GPT-2 mimarisinde 91.986.432 parametreli, 12 katmanlı bir model sıfırdan başlatıldı; batch 1, FP32 ağırlıklar/AdamW durumu ve BF16 autocast kullanıldı. Sekiz parçanın toplamı 792 içerik tokenıydı.

Kesintisiz sekiz adımlık referansla, dört adım sonunda model, optimizer, CPU/CUDA rastgelelik durumu ve adım konumu kaydedildikten sonra işlemden aniden çıkılan ve ayrı süreçte dört adım devam eden koşu karşılaştırıldı. Aynı makine ve deterministik ayarlarda model tensörleri, optimizer durumu ve son dört kayıp birebir eşleşti. Kontrol noktası eğitim dosyası, tokenizer, ilgili kod ve kütüphane sürümü özetleriyle doğrulandı. Tokenizer dosyasına yalnızca satır sonu eklenerek yapılan ayrı negatif denemede devam işlemi farklı dosya özeti nedeniyle reddedildi; bu ret [sayısal rapora](reports/real-data-restart-20261206.json) otomatik olarak dahil edilmedi. Gerçek metin, tokenizer, kontrol noktası ve ağırlıklar yayımlanmadı.

Devam sürecinde PyTorch tepe ayrılmış belleği 1.915.949.056 bayt, tepe rezerve bellek 2.183.135.232 bayttı; diğer süreçler ve tüm sistem kullanımı bu sayılara dahil değildir. Bu yalnızca **sekiz kısa belgeyle yapılmış altyapı deneyidir**. Uzun koşu, çoklu epoch, gerçek veri yükleyicisinin işçi/sampler durumu, öğrenme oranı zamanlayıcısı, farklı donanım, yazma sırasında kesinti ve model kalitesi denenmedi. Kod, genel veya üretime hazır eğitim sistemi değildir. Kaynak ve mahremiyet incelemesi yapılmamış pilot, model yayımı için veri onayı sayılmaz.

```sh
~/mistizik/ml-env/bin/python real_data_restart.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --tokenizer /yerel/tokenizer.json --output data/gercek-veri-restart-yeni
```

Komut iki büyük yerel kontrol noktası oluşturur; boş alanı kontrol edin ve yalnızca güvenilir, kendi oluşturduğunuz kontrol noktalarını kullanın.

## 12B QLoRA denemesi: Colab T4

2026-12-08'de revision-pinned `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` ile 2.048-token, batch-1 LoRA adımı denendi. T4'ün 14,56 GiB VRAM'i vardı; NF4 4-bit temel ağırlıklar yüklendi. Rank-4 LoRA (`q_proj`, `v_proj`) ve gradient checkpointing ile ileri/geri geçişte 1 GiB ek ayırma gerekirken yalnızca 0,67 GiB boş kaldı ve adım OOM verdi. `nvidia-smi` tepe kullanımı 14.227 MiB idi. Ayrıntılar [makinece okunur raporda](reports/qlora-12b-mistral-nemo-t4-20261208.json).

Sonuç: bu 12B/4-bit düzeni test edilen T4'te 2k bağlamda eğitilemedi; 8 GiB kart için uygun olduğuna dair kanıt yok. Ağırlıkların yüklenmesi tek başına eğitim yapılabildiği anlamına gelmiyor. Bu koşuda proje verisi kullanılmadı, adaptör kaydedilmedi ve model eğitilmedi. Bir sonraki anlamlı deneme daha büyük VRAM'li bulut kartında veya doğrulanmış CPU aktivasyon offload'u ve daha kısa bağlamla yapılmalı; kapasite sonucu kalite veya eğitim verisi onayı sayılmaz.
