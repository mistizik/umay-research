# Ön inceleme sonuçları

## Umay 1.0 için Türkçe-İngilizce sohbet SFT adayı hazırlandı

11.520 satır (9.074 train / 1.275 validation / 1.171 test) üç sabit kaynak ve dil başına tek sistem istemiyle hazırlandı. Türkçe sentetik iki kaynağa, İngilizce ise yalnız incelenmiş OASST1 ilk yanıt çiftlerine dayanıyor. Bu bir pilot adayıdır; insan kalite incelemesi, hak/atıf onayı ve kör dış değerlendirme yoktur. [Kapsam ve tekrar komutu](umay10-chat-sft-candidate-20261208.md), [kaynak/output hash manifesti](umay10-chat-sft-candidate-20261208.json).

## OpenAssistant OASST1 Türkçe kapsamı — iki dilli kullanım için yetersiz

Sabit hazır dışa aktarımda 41.305 İngilizce mesaj ve yalnızca 37 Türkçe mesaj/9 konuşma ağacı var. Hub kartında Türkçe listelense de bu revizyon Türkçe SFT ihtiyacını karşılamıyor. [Denetim ve tekrar komutu](oasst1-language-coverage-fdf72ae.md), [toplu sayımlar](oasst1-language-coverage-fdf72ae.json).

## İki dilli SFT adayı: Akisame v1.0 — bekletildi

15.499 satırlı sabit Akisame JSONL'ı yerel karantinaya indirildi ve ham metin yayımlanmadan yapısal olarak tarandı. Karttaki kaynak sayılarının toplamı 12.495; gerçek dosyada 5.597 agentic ve 6.077 Turkish-GPT4 satırı var. `No Robots` bileşeni CC BY-NC 4.0 olduğundan ticari model için dışlandı; diğer bileşenlerin kaynak/lisans zinciri de bağımsız doğrulanamadı. Bu aday Umay 1.0 eğitimine alınmadı. [Denetim ve tekrar komutu](akisame-sft-audit-f4c0ebe5.md), [toplu ölçümler](akisame-sft-audit-f4c0ebe5.json).

## MOT v1.11 Türkçe-İngilizce kaynak taraması — 8 Aralık 2026

İki Türkçe VOA ve bir İngilizce VOA arşivi indirildi, byte boyutu/SHA-256 sabitlendi, güvenli arşiv yolları doğrulandı ve 538.068 haber JSON kaydı tarandı. 434.246 benzersiz normalize edilmiş başlık-gövde parmak izi kaldı; tekrarların çoğu Türkçe sitelerin aynı haberleri. E-posta ve geniş telefon benzeri sayı eşleşmeleri doğrulanmış PII değildir. MOT'un CC BY 4.0/kamu malı kaynak beyanı yararlı olsa da bu yalnız VOA haberlerinden oluşan veri insan hak/mahremiyet incelemesi, near-dedup ve kalite kontrolü bekliyor. **İndirildi ve teknik olarak tarandı; Umay eğitimine onaylanmadı.** [Detay ve sınırlamalar](mot-v1.11-source-audit-20261208.md), [makine ölçümleri ve hash'ler](mot-v1.11-source-audit-20261208.json).

### Aynı korpusta dört tokenizer — bağımsız haber tanısı

13.302 hash-seçimli MOT haberiyle sabit BPE, WordPiece, HF Unigram ve SentencePiece Unigram dosyaları karşılaştırıldı. BPE iki dilde de token/UTF-8 bayt ölçüsünde en düşük; eşleştirilmiş doküman-bootstrap farkları sıfırdan yüksek. WordPiece'in İngilizce örneklemde 3 geri-dönüş hatası var. Bu yalnız sıkıştırma ve metni geri oluşturma ölçüsü; morfoloji ve küçük LM sonuçlarıyla birlikte okunmalı, dil-modeli kalitesi veya nihai tokenizer kararı sayılmamalı. [Rapor ve tekrar komutu](tokenizer-mot-v1.11-diagnostic-20261208.md), [makine ölçümleri](tokenizer-mot-v1.11-diagnostic-20261208-verified.json).

### WordPiece `##` çakışma düzeltmesi

Üç hatanın nedeni minimal `\n###` örneğinde yeniden üretildi: `##` devam belirteci ByteLevel metnindeki literal `###` ile çakışıp iki karakteri siliyordu. Eğitim/decoder aynı `U+E000` sentinelini kullanacak şekilde güncellendi; aynı dış örneklemde yeniden eğitilip çalıştırılan 13.302 belge için bütün adaylarda bilinmeyen token ve round-trip hatası sıfırlandı. Yeni WordPiece'in token/byte sonucu öncekiyle aynı yuvarlama düzeyinde; BPE iki dilde de sıkıştırmada önde. [Hata analizi, hash'ler ve tekrar komutu](tokenizer-mot-v1.11-sentinel-prefix-20261208.md), [fit ölçümleri](tokenizer-mot-sentinel-fit-20261208.json), [güncel dış test](tokenizer-mot-v1.11-sentinel-prefix-20261208.json).

## Kaggle Qwen3.5-4B sentetik diyalog SFT pilotu — 8 Aralık 2026

Sabitleştirilmiş 4B temel model/tokenizer ve `3nesdeniz/turkish-daily-dialogues-5k` kaynağından seçilen 32 train + 32 eval örneğiyle dört QLoRA optimizer adımı başarıyla tamamlandı. PyTorch allocator 7,75 GiB ile sınırlandı; gözlenen tepe tahsis/rezervasyon 4,33/5,40 GiB, eval assistant-token loss'u 3,1751'den 3,0632'ye indi. [Makinece okunur ölçüm](kaggle-qwen35-4b-daily-dialogues-pilot-20261208.json). Daha önceki prefix-token maskesi Qwen 3.5'in konuşmanın son assistant mesajına göre değişen `<think>` biçimi yüzünden başarısız olmuştu. Offset tabanlı düzeltme, gerçek 4B tokenizer ile tüm 3.950 train ve 525 eval satırını hatasız kodladı.

Bu yalnızca sentetik SFT hattı ve allocator-sınırı pilotudur: gerçek 8 GiB kart değildir, ana korpus değildir, 12B değildir, 128k eğitimi değildir ve model kalitesini kanıtlamaz. Veri lisansı/cevap kalitesi ayrıca onaylanmadı; adapter Kaggle geçici diskinde kaldı ve oturum durduruldu.

## Tam ölçekli Türkçe korpus adayı — 8 Aralık 2026

[Ethosoft/Turkish_corpus](https://huggingface.co/datasets/Ethosoft/Turkish_corpus) `c85caaa392cd5d7857c1e902f71a9910b13850c2` revizyonunun tüm 133 Parquet parçası (9.310.333.786 bayt) git dışı karantinaya indirildi; tam, sayfalanmış Hub manifestindeki her LFS SHA-256 eşleşti. [Tam kapsamlı içerik taraması](ethosoft-turkish-corpus-full-audit-20261208.json) 6.650.000 satırın tamamında sıfır boş metin, 0 `n_chars`/`n_words` tutarsızlığı, 6.648.272 satırda Türkçeye özgü harf, 197.054 satırda sınırlı PII örüntüsü (113.734 e-posta, 93.201 cep telefonu, 45 etiketli TCKN, 269 etiketli vergi numarası; alt toplamlar örtüşebilir), 1.219.090 telif ibaresi sinyali ve 179 HTML sinyali buldu. Yayıncı `text_hash` alanında tekrar görülmedi; hash algoritması doğrulanmadı. Bütün satırlar yalnız `ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0` kaynağına, `train` bölümüne ve `text` alanına işaret ediyor; bağımsız validation/test bölümü yok. Türkçe harf işareti dil doğrulaması değildir; PII/telif desenleri kapsamlı değildir. Dataset kartı MIT derken README upstream kaynak koşullarının ayrıca incelenmesini istiyor. Mahremiyet, upstream hakları, semantik kalite ve benchmark sızıntısı tamamlanmadığından **bu veri indirildi ve tam teknik taraması yapıldı, ama Umay eğitimine hazır/onaylı değil; karantinada kalıyor**. Denetimi yeniden çalıştır: `nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python312.withPackages (ps: [ ps.pyarrow ])' --command python audit_ethosoft_turkish_corpus.py data/quarantine-ethosoft-turkish-corpus-c85caaa3 --output /tmp/ethosoft-audit.json`; iki hedefli test `python -m unittest -v test_audit_ethosoft_turkish_corpus` ile geçer.

## Güncel veri erişimi — 8 Aralık 2026

TürkçeFineWeb2-Cleaned'in 203 Parquet parçasının (70,47 GB) indirildiğini söyleyen eski rapor, ev sunucusundaki geçmiş koşuyu anlatır. Sunucu şu an kapalı olduğundan bu çalışma alanında tam kopyanın durduğunu varsaymıyorum. Yerel kontrolde yalnız `0000.parquet` ve `0101.parquet` bulundu (toplam 712.634.197 bayt); ikisinin SHA-256 değeri sabitlenmiş kaynak manifestiyle eşleşti. Bu makinede 30 GiB boş alan var; kalan kaynak buraya sığmıyor. Dolayısıyla veri şu an yerel eğitim kümesi olarak mevcut değil. Lisans, mahremiyet, kalite ve benchmark sızıntısı incelemesi tamamlanana kadar karantinada. [Güncel erişim kanıtı](fineweb2-current-availability-20261208.json).

## Umay eğitim verisi ve model durumu — 8 Aralık 2026

Dar kapsamlı SFT adayı **hazırlandı ve 12B QLoRA ile tam 5.000 satırlık koşu yapıldı**: `Uunan/turkish-knowledge-sft` kaynağından 5.000 train / 1.000 aynı-kaynak eval örneği seçildi; 625 adım tamamlandı. 12B adapter arşivi özel Drive'a kaydedildi. Ancak kaynak sentetik ve yayıncı beyanlı lisans, otomatik PII taraması, aynı-kaynak değerlendirme ve 12 istemlik sohbet kontrolü genel kaliteyi kanıtlamıyor; ölçülen tepe VRAM 14,918 GiB olduğundan 8 GiB hedefi de sağlanmadı. Pilot çıktısında belirgin Türkçe ve görev hataları görüldü. Bu nedenle **dar SFT veri/pilot koşusu mevcut; genel Umay 1.0 için yeterli, kalite ve hak incelemesi tamamlanmış eğitim korpusu ile yayıma hazır model mevcut değil**. Ayrıntılar: [5k SFT koşusu](umay-12b-5k-sft-pilot-20261208.md), [genel SFT kaynak denetimi](turkish-knowledge-sft-full-audit-20261208.json).

## Çok turlu Türkçe sohbet SFT adayı — 8 Aralık 2026

[Turkish Daily Dialogues 5K](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k/tree/ed5f958a1e0d115c74f74e5cdde692ec80e594c0) sabit revizyondan yerelde indirildi; train/validation/test kaynak SHA-256 değerleri yayıncı `SHA256SUMS` ile eşleşti. Kaynak kartı 5.000 sentetik konuşma, 35 gündelik konu, 4/6/8 dönüş ve CC BY 4.0 beyan ediyor. Otomatik denetim 3.950/525/525 split'i, her split'te 35 konuyu, sıfır normalize tam-diyalog kesişimini, sıfır senaryo ailesi kesişimini ve sınırlı e-posta/telefon/TCKN örüntülerinde sıfır eşleşmeyi doğruladı. Yeniden hazırlamak için `python prepare_turkish_daily_dialogues_sft.py --source-dir data/quarantine-turkish-daily-dialogues-5k-ed5f958a --output /tmp/umay-daily-dialogues-sft` komutu kullanılır (çıktı dizini önceden mevcut olmamalı). [Hazırlık raporu](turkish-daily-dialogues-sft-prep-20261208.json).

Pinned Mistral-Nemo tokenizer'ıyla 3.950 train kaydının tamamı 2.048-token pencereye sığdı (medyan 110, p95 146, en çok 164 token); train'de 12.634 assistant dönüşü ve 179.666 hedef tokenı var. [Tokenizer ön kontrolü](turkish-daily-dialogues-tokenizer-preflight-20261208.json). [Model deposundaki `train_umay_12b_qlora.py`](https://github.com/mistizik/umay/blob/5384adf85ba27d72052fcb8a9256b734678bc664/train_umay_12b_qlora.py), tüm assistant dönüşlerini hedefe alıp kullanıcı dönüşlerini loss dışında tutacak şekilde güncellendi; Nix ortamındaki gerçek tokenizer'la train/validation/test satırlarının tümü önek uyumundan geçti. Test split'i hazırlama/eğitim akışında train'e karıştırılmıyor. Ön kontrolü yinelemek için `PYTHONPATH=/mutlak/yol/umay nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.transformers ps.tokenizers ps.sentencepiece ps.jinja2 ])' --command python audit_turkish_daily_dialogues_tokenizer.py --prepared-dir data/quarantine-turkish-daily-dialogues-sft-20261208-recheck --output /tmp/umay-daily-dialogues-tokenizer-audit.json` komutu kullanılır.

Bu yalnız küçük, AI-destekli senaryolardan deterministik biçimde oluşturulmuş sohbet biçimi adayıdır; yayıncı da bunu gerçek insan konuşmalarının yerine koymadığını söylüyor. `user`/`assistant` rolleri genel konuşmacı etiketleridir, cevap doğruluğu veya tercih etiketi değildir. Doğallık ve tekrar için insan incelemesi, model eğitimi ve daha geniş bağımsız Türkçe ölçüm yapılmadı; bu veri Umay'ın genel corpus'u, memur/muhasebe eğitimi veya kalite kanıtı sayılamaz. Atıf ve kaynak bildirimleri pilotla birlikte korunmalıdır.

## Uzun bağlam ve 8 GiB model adayları — 8 Aralık 2026

Mistral Nemo 12B'nin BF16 KV önbelleği 128K'da yaklaşık 20 GiB tutarken, Qwen3.5-9B'nin hibrit lineer/tam-attention mimarisi için kaba tahmin yaklaşık 4 GiB'dir. Qwen3.5 Türkçe kalite testinden geçmedi ve tam modelin 8 GiB'ye sığdığı doğrulanmadı; karşılaştırma ve bellek hesabı [araştırma notunda](long-context-model-candidates-20261208.md).

### 12B QLoRA pilot yedekleri — 8 Aralık 2026

İki ayrı adapter ZIP'i yerel Downloads klasörüne ve özel Drive klasörüne kaydedildi; Drive'dan geri indirilen kopyaların boyutu/SHA-256'sı eşleşti ve ZIP testleri geçti. Colab runtime kapatıldı. Eğitim ayarları, iki dosyanın Drive bağlantısı ve hashleri [handoff raporunda](umay-12b-qlora-pilot-handoff-20261208.md). Bunlar konuşulabilir, yayınlanmaya hazır Umay 1.0 değil; sentetik görevler için deneysel LoRA adapter'larıdır.

## BellaTurca büyük korpus kaynak manifesti — 7 Aralık 2026

Hugging Face API'sindeki sabit beş alt-depo toplam 344 dosya ve 262,345 GB bildiriyor; ana koleksiyon deposu aynı verilerin bir kısmını kopyaladığı için ayrıca eklenmedi. Kartın 246,5 GB iddiası ile güncel manifest toplamı arasındaki fark açıkta. CC BY-SA 4.0 kart etiketi, upstream kaynak izinleri, mahremiyet, kalite veya Umay ağırlıklarının dağıtım koşulları için onay sayılmıyor. [Makinece okunur tarama](bellaturca-source-screen-20261207.json); indirme ve eğitim onayı verilmedi.

## Türkçe eğitim kaynağı kısa listesi — 7 Aralık 2026

BellaTurca geniş ön-eğitim adayı, Cosmos daha küçük genel web derlemi ve MoganAI sentetik belge seti belge/OCR uyarlama adayı olarak ayrıldı. FineWeb-2 Categorized kartında API lisans alanı bulunmadığından bekletildi. Tüm kaynaklar için revision, dosya boyutu, rol, iddialar ve açık kalite/hak kapıları [raporda](turkish-corpus-shortlist-20261207.json); hiçbiri bu taramada indirilmedi veya eğitime onaylanmadı.

[TR-DocVQA-Synth](https://huggingface.co/datasets/Ethosoft/TR-DocVQA-Synth/tree/1f1ee4ba172c85a461fcbb62d41ddb04831f9736) ayrı bir görüntülü belge-VQA adayıdır: sabit Hub manifesti 15.000 PNG ve toplam 5,15 GB; kart 12.000/1.500/1.500 belge train/validation/test bölmeleri ve CC BY 4.0 veri lisansı beyan ediyor. İlk taramada veri indirilmedi; daha sonra seçilmiş JSON/CSV metadata, annotation ve source-record dosyaları indirildi ve ayrıca denetlendi. Görsel dosyaları indirilmedi. Test split'i herkese açık olduğundan gizli test sayılmaz. Metin tabanlı mevcut Umay bunu doğrudan görüntü olarak tüketemez; Fatrocu'nun OCR/vision hattı veya metinden sınırlı değerlendirme için ayrı tutulmalı. [Tarama raporu](tr-docvqa-synth-source-screen-20261207.json).

Sabit revizyondan JSON/CSV metadata, annotations, source records ve yayıncı doğrulama raporları (yaklaşık 113 MB) ayrıca indirildi; 15.000 document/source kaydının eşleşmesi, 235.000 QA satırının split, tür, alan referansı, görsel yolu ve belge başına soru sayısı denetlendi. Türkçe tarih/para biçimi normalize edilince 235.000 cevabın tamamı kendi source-record alanıyla eşleşti. Her split'te yalnızca 53 farklı soru/alan şablonu ve 37 alan adı var; train, validation ve test çiftlerinin her birinde 53 şablonun tamamı ortak. Dolayısıyla ayırma belge/değer düzeyinde; yeni soru biçimine genelleme sınamıyor. Tüm yapısal sayaçlar geçti. Decimal yarım-yukarı kuruş hesabında 5.000 faturanın 17.569 satırında hesap uyuşmazlığı görülmedi; 5.000 teklifin 25.038 satırında yalnız 9 indirim tutarı teorik yüzde hesabından 1 kuruş farklıydı. Bu, yayımlayıcının ürettiği sentetik kaynak kayıtlarının iç tutarlılık kontrolüdür; görüntüden okuma, gerçek dünya/vergisel doğruluk veya model başarısı değildir. Görseller indirilmedi ve test bölümü herkese açık olduğundan gizli ölçüt sayılmaz. Ham JSON/CSV karantinada kalır; [ham metinsiz denetim raporu](tr-docvqa-synth-content-audit-20261207.json) kaynak SHA-256'larını içerir. Yeniden çalıştırma: `python audit_tr_docvqa_synth.py data/quarantine-tr-docvqa-synth-1f1ee4ba --output reports/yeni-tr-docvqa-audit.json`; birim testleri `python -m unittest -v test_audit_tr_docvqa_synth.py` ile çalışır. Beş küçük test geçerli join'ı, kayıp alanı, ortak prompt şablonlarını, tarih/para normalizasyonunu ve kuruş sapmasını doğrular.

### Yapılandırılmış kayıt SFT adayı — 8 Aralık 2026

`prepare_tr_docvqa_sft.py`, sabit sentetik kaynağın train bölümünden 1.500 belgeye dengeli 3.000 QA; ayrı validation bölümünden 300 belgeye dengeli 600 QA seçer. Her hedefi source-record alanına karşı yeniden doğrular; seed ve tüm giriş/çıkış SHA-256'ları [hazırlık raporunda](tr-docvqa-synth-structured-sft-prep-20261208.json). Ham kayıtlar git-ignored `data/quarantine-trdocvqa-structured-sft-20261208-final/` dizininde kalır; sıkıştırılmış paket `umay-docqa-structured-sft-20261208.zip` adıyla daha önce veri depolamak için belirtilen Drive klasörüne yüklendi. Bu, JSON biçiminde sentetik yapılandırılmış kayıt QA'sıdır; OCR, sayfa düzeni, gerçek evrak veya genel Türkçe sohbet başarısı değildir. Test anotasyonları örnek oluşturucuda kullanılmadı; kamusal soru şablonları train/validation/test arasında ortak olduğundan kör benchmark iddiası yoktur. Kart CC BY 4.0 der; dağıtımda atıf ve bildirim korunmalı. İleri testte 3.000/600 kalıp-ayrık bölme ile 12B QLoRA adaptör pilotu eğitildi; 375 adım ve 128 örnekli masked değerlendirme sonucu, veri SHA'ları ve sınırlamalar [handoff raporunda](umay-12b-qlora-pilot-handoff-20261208.md) yer alıyor. Bu düşük kaynaklı sentetik görev deneyi genel sohbet modeli veya yayınlanmaya hazır Umay değildir. Önceki 0.6B validation sonucu soru kalıplarının train ve validation'da ortak olması nedeniyle kalıp genellemesini ölçmüyordu.

İlk 0.6B validation sonucu soru kalıplarının train ve validation'da ortak olması nedeniyle kalıp genellemesini ölçmüyordu. Yeni bölme sadece train annotation'larından 11/53 tam `(question, field)` kalıbını tutup ayırdı; seçilen train ve evaluation örneklerinde kalıp ve belge kimliği kesişimleri sıfırdır. 12B pilot bu bölmeyle eğitildi ancak önceki 0.6B adaptöre uygulanamaz. Ayrıntılar, SHA'lar ve bölme komutu [kalıp-ayrık raporda](tr-docvqa-template-holdout-20261208.md); ham bölmeler `data/quarantine-trdocvqa-template-holdout-20261208/` altında Git dışında kalır.

## Resmî mevzuat kaynağı — UYAP API tek kayıt tanısı — 7 Aralık 2026

Adalet Bakanlığının kamuya açık UYAP Mevzuat arayüzünün kullandığı uç noktalarla bir mevzuat türü listesi, 5018 sayılı Kanun araması ve aynı tek belge için iki içerik isteği yapıldı. Belge metni saklanmadı. Sürüm ve hash bilgisi, kaynak/izin sınırı ve açık riskler [raporda](uyap-mevzuat-api-screen-20261207.json) kayıtlıdır. Bu aday mevzuat metniyle sınırlıdır; içtihat/veri tabanı veya hizmet şartlarının izni çözülmedi ve eğitim onayı verilmedi.

## SIGMORPHON 2024 Türkçe çekim adayı — 7 Aralık 2026

Resmî README 380 lemma ve ortalama 211,2 biçimlik Türkçe paradigmalar bildiriyor. Sabit commit'in tüm 11 dosyalı Git ağacında lisans bildirimi bulunmadı; `data/tur.tsv` indirilmedi. README, oracle çağrılarının puana işlendiğini ve sıfırlanamadığını belirttiği için oracle'a hiç istek yapılmadı. Kaynak, kapsam ve karar [raporda](sigmorphon-2024-screen-20261207.json) bulunur.

## TWT morfoloji sınırı tokenizer ön ölçümü — 7 Aralık 2026

`twt_morphology_probe.py` BPE, WordPiece ve Unigram tokenizer'larını aynı TWT `web` ve `wiki` örneklerinde, altın iç-sözcük çekim grubu sınırlarına göre ölçer. Kullanılan dosya karmaları ve tokenizer SHA-256 değerleri [makinece okunur raporda](twt-morphology-20261207.json) bulunur. Split, Google okuyucusuyla aynı biçimde her dosya için ayrı ve cümle sırası mod 10 ile belirlendi; test bölümü puanlamaya katılmadı. Puanlanan cümlelerde yüzey biçimlerinin CoNLL-U'daki `# text` alanını tam kurduğu doğrulanır.

Lemma sızıntısına daha geniş bir tanı eklemek için resmi test cümleleri dışarıda bırakıldı ve train+dev'deki lemma'lar kaynaktan bağımsız, sabit SHA-256 kuralıyla reference/holdout gruplarına ayrıldı. [Yeni rapor](twt-morphology-lemma-group-20261207.json), web'de 280/1.426 ve wiki'de 465/2.159 held-out lemma içerir; gruplar tokenizer'lar arasında eşleşir ve paired bootstrap lemma kümelerini örnekler. Holdout web/wiki recall BPE 0,7314/0,7428; WordPiece 0,7536/0,7479; Unigram 0,8026/0,7711 çıktı. Unigram-BPE recall farkının bootstrap aralığı web'de sıfır dışındayken wiki'de sıfırı kapsar. Bunlar yalnızca tek TWT sürümündeki morfem-sınırı proxy'sidir; bağımsız kaynak, model kalitesi veya tokenizer seçimi kanıtı değildir. Tam metrikler ve seçim kuralı yeni JSON raporundadır.

Geliştirme ölçümleri sabitlendikten sonra, daha önce puanlanmamış resmi test cümleleri üç tokenizer için bir kez çalıştırıldı ([nihai TWT test raporu](twt-morphology-official-test-20261207.json)). Unigram'ın BPE'ye göre recall farkı web'de +0,0244 (95% aralık -0,0055 ila +0,0564), wiki'de +0,0302 (+0,0094 ila +0,0532); precision farkı iki kaynakta da yaklaşık -0,024. WordPiece iki ölçütte de daha düşük çıktı. Test cümleleri bundan sonra ayar/karar için kullanılmamalı. Tek treebank sürümündeki morfem sınırı uyumu genel tokenizer veya model kalitesi değildir.

Tekrar komutu, `tokenizers` paketini sağlayan Nix ortamında ayrı bir çıktı adıyla çalıştırılabilir: `nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ])' --command python twt_morphology_probe.py --score-official-test --output /tmp/twt-morphology-reproduced.json`. Resmî test split'i cümle düzeyinde ayrıdır, ancak aynı lemma'ların bir bölümü train'de de yer alır; bu yüzden rapor test lemma örtüşmesini kaydeder ve ek, lemma-gruplu holdout tanısını ayrı tutar.

## UD Turkish-BOUN bağımsız tokenizer verimlilik tanısı — 7 Aralık 2026

[Resmi UD Turkish-BOUN deposunun](https://github.com/UniversalDependencies/UD_Turkish-BOUN/tree/09521f40c90904df85524b8e0b43afba6e4c7823) sabit test split'iyle yapılan [karşılaştırma](ud-turkish-boun-tokenizer-20261207.json) TWT dışı 979 test cümlesi ve 12.015 yazılı sözcük kullandı. BPE / WordPiece / Unigram token/UTF-8 bayt oranı 0,4011 / 0,4542 / 0,4316; sözcük başına token 2,451 / 2,776 / 2,638 çıktı. Üçünde de encode/decode hatası yoktu. BPE bu ölçüde daha sıkı paketlerken Unigram WordPiece'ten daha az böldü. UD FEATS morfolojik kategori etiketleridir, altın morfem-sınırı değildir; bu rapor token verimliliği/kelime bölünmesi tanısıdır, model kalitesi veya nihai tokenizer seçimi değil.

Kaynak kartı [CC BY-SA 4.0](https://github.com/UniversalDependencies/UD_Turkish-BOUN/blob/09521f40c90904df85524b8e0b43afba6e4c7823/LICENSE.txt) bildirir. Ham test dosyası `data/` altında git dışı kaldı; raporda metin değil toplu istatistik ve hash'ler vardır. Sabit CoNLL-U dosyasıyla `python ud_boun_tokenizer_probe.py --test <tr_boun-ud-test.conllu> --output /tmp/ud-boun-reproduced.json` komutu ve Nix ortamında `tokenizers` bağımlılığı kullanılarak tekrarlanabilir.

Sabit kaynağı yeniden almak ve raporu üretmek için:

```sh
git clone --filter=blob:none --no-checkout https://github.com/UniversalDependencies/UD_Turkish-BOUN.git data/cache/ud-turkish-boun
git -C data/cache/ud-turkish-boun checkout --detach 09521f40c90904df85524b8e0b43afba6e4c7823
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ])' --command python ud_boun_tokenizer_probe.py --test data/cache/ud-turkish-boun/tr_boun-ud-test.conllu --output /tmp/ud-boun-reproduced.json
```

[Örtüşme raporu](ud-turkish-boun-overlap-20261207.json) aynı sabit BOUN test dosyasını `corpus-20261204T154601Z`, `corpus-20261206T094310Z` ve `corpus-20261206T192736Z` doğrulanmış pilotlarının tüm split'lerine karşı denetler. Birebir normalize eşleşme ve en az beş ayrı 5-gramı olan cümlede %80+ 5-gram kapsaması aranır. Yeniden üretmek için `python audit_boun_overlap.py --test data/cache/ud-turkish-boun/tr_boun-ud-test.conllu --compare-corpus data/corpus-20261204T154601Z --compare-corpus data/corpus-20261206T094310Z --compare-corpus data/corpus-20261206T192736Z --output /tmp/boun-overlap-reproduced.json` komutunu kullan. Sıfır sonuç, karşılaştırılmayan veya paraphrase kaynaklı sızıntıyı dışlamaz.

Dev sonuçları: web/wiki morfem sınırı recall BPE 0,7538/0,7473; WordPiece 0,7064/0,6915; Unigram 0,8052/0,7815. Token sınırı precision sırasıyla BPE 0,3741/0,3659; WordPiece 0,3050/0,3007; Unigram 0,3566/0,3511. Dev'de üçünde de geri dönüş hatası görülmedi. Cümle kümeli, eşleştirilmiş 2.000 tekrarlı bootstrap'ta Unigram-BPE recall farkı web'de +0,0515 (95% aralık +0,0258 ila +0,0766), wiki'de +0,0342 (+0,0117 ila +0,0569); precision farkı web'de -0,0175 (-0,0305 ila -0,0045), wiki'de -0,0147 (-0,0265 ila -0,0033) çıktı. Bu aralıklar yalnızca bu önceden eğitilmiş tokenizer'ların TWT dev cümlelerindeki sınır uyumu farkını ölçer; token sayısı, aşağı-akış dil modeli başarısı, bağımsız örneklem veya nihai tokenizer seçimi değildir. Token sayıları yalnızca iç çekim sınırı olan yüzey kelimelerine aittir. Resmî cümle split'i lemma düzeyinde gruplanmadığından aynı lemma train ve dev'de bulunabilir. Ek bir dev tanısı, iki kaynağın resmî eğitim cümlelerinde bulunmayan lemma'ları seçti: web'de 36 ve wiki'de 90 biçimbilimli kelime örneği. Bu küçük dilimde web/wiki recall BPE 0,7442/0,8099; WordPiece 0,7907/0,8264; Unigram 0,8372/0,8843. Üçünde de decode kayıpsızdı. Sayılar küçük ve bu hâlâ yalnızca sınır uyumu proxy'si; tokenizer kalitesi veya model başarımı sonucu değil. Yöntem ve sınırlamalar [TOKENIZER-PILOT.md](../TOKENIZER-PILOT.md) içinde.

## Umay eğitim stratejisi — 7 Aralık 2026

Chinchilla, DoReMi, Phi-1, LIMA, STaR, süreç denetimi ve LongLoRA birincil makalelerinden Umay için kararlar çıkarıldı. Öneri: uygun hazır temel modeli ve kendi tokenizer'ını koru; karantinadaki web korpusunu temizleme/lisans incelemesinden geçirmeden eğitime verme; önce kısa bağlamlı QLoRA, ardından doğrulanmış görevler ve uzun bağlam testleri. Bu bir strateji notudur, eğitim sonucu değildir. Kaynaklar, kapsam ve açık riskler [EGITIM-STRATEJISI.md](../EGITIM-STRATEJISI.md) dosyasında.

7 Aralık'ta HGA'nın uzun-bağlam QLoRA uyarlaması da incelendi: 8B model için 16 GB kartta 16k eğitim raporlanıyor; 128k yalnızca değerlendirme bağlamı, 8 GB/12B uyumluluğu gösterilmemiş. TBPTT gradyan sınırı ve makalede bildirilen uzun-koşu nedensel sızıntı riski nedeniyle Umay'a alınmadı; sınırlı ve dense kontrollü bir pilot için araştırma adayı olarak bırakıldı.

7 Aralık'taki aday güncellemesi Qwen3.5-9B'nin hibrit dikkat yapısından 128k/256k BF16 K/V önbelleği için yaklaşık 4/8 GiB hesaplıyor. Bu yalnızca dikkat önbelleği bileşenidir; QLoRA veya 8 GB üzerinde tam model için sığma deneyi değildir. Hesap varsayımları ve karşılaştırma planı [eğitim stratejisinde](../EGITIM-STRATEJISI.md) yer alıyor.

`tokenizer-validation-2.json`, `corpus-20261204T154713Z` eğitim bölümüyle eğitilen üç tokenizer'ın doğrulama bölümü sonuçlarıdır. Dosya, veri ve tokenizer SHA-256 özetlerini ve kütüphane sürümünü içerir. Diller ve kaynak türleri ayrıca raporlanır; süreler yalnızca tek koşudaki kaba ölçümlerdir.

`tokenizer-probe-2.json`, aynı tokenizer'ların 35 elle yazılmış sentetik cümleyle yapılan tanı testidir. Sorular [probes/turkce-01.jsonl](../probes/turkce-01.jsonl) dosyasındadır. Bu örnekler, gündelik yazım, ekler, teknik terimler ve Unicode/kod kenar durumlarını kontrol etmek içindir; Türkçe performansını temsil eden bağımsız bir benchmark değildir.

Bu koşuda beş gündelik Türkçe örneğin toplamı BPE'de 87, WordPiece'te 89, Unigram'da 97 token oldu. Beş Unicode/kod örneğinde WordPiece iki bilinmeyen token ve iki geri dönüş hatası gösterirken diğerleri bunları kayıpsız döndürdü. Küçük veya sentetik örneklerde iyi token/bayt değerleri model kalitesi sonucuna dönüşmez. Önceki pilot test bölümünü kullandığından o bölüm artık bağımsız bir nihai test olarak sunulmamalıdır. Yeni veriler ve daha geniş kaynaklardan, eğitim ve seçim sürecinde görülmemiş değerlendirme gerekir.

`tokenizer-paired-2.json`, aynı doğrulama belgeleri üzerinde BPE ve WordPiece token/bayt farkını kaynak türüne göre eşleştirilmiş olarak inceler. Fark BPE eksi WordPiece'tir; 500 yeniden örneklemeli, sabit tohumlu aralıklar yalnızca bağımsız belge varsayımına dayanan keşif amaçlı göstergelerdir. Sentetik şablonlar ve sistematik örnekleme bu varsayımı bozabilir. Ölçüm model başarısı, gerçek kullanıcı çeşitliliği veya nedensel üstünlük kanıtı değildir.

## Aralıklı kaynak örneklemesi — ikinci ön inceleme

`tokenizer-evenly-validation-1.json`, `tokenizer-evenly-probe-1.json` ve `tokenizer-evenly-paired-1.json` aynı üç yöntemin `corpus-20261204T165527Z` ile yapılan sonraki ön deneyidir. Küme, kaynakların ilk sayfaları yerine boyutları boyunca aralıklı sayfalardan ve her metinde deterministik seçilmiş 512 karakterlik bir pencereden oluşturuldu. 4.931 filtrelenmiş kayıt arasından 3.672 kayıt seçildi: 2.888 eğitim, 376 doğrulama ve 408 test. Üç bölümde Türkçe payı bayt açısından yaklaşık %80'dir. Normalize birebir filtresi 1, seçili SimHash filtresi 64 kaydı çıkardı; bu başka tekrar olmadığı anlamına gelmez.

| Yöntem | Doğrulama TR token/bayt | Doğrulama EN token/bayt | Geri dönüş hatası TR / EN | Bilinmeyen token TR / EN |
|---|---:|---:|---:|---:|
| BPE | 0,2860 | 0,3455 | 0 / 0 | 0 / 0 |
| WordPiece | 0,2900 | 0,3486 | 0 / 1 | 0 / 4 |
| Unigram | 0,3245 | 0,3687 | 0 / 0 | 0 / 0 |

Sentetik tanı sorularında WordPiece Unicode/kod grubunda da 1 geri dönüş hatası ve 2 bilinmeyen token verdi. Örnek seti çok küçüktür; bunlar adayın bu uygulamadaki kapsama sorunudur, bütün WordPiece uygulamaları hakkında iddia değildir. İngilizce doğrulama yalnızca 69 Wikipedia kaydından oluşur. Türkçe belge ve diyalog kaynakları sentetiktir; gerçek günlük yazım ve belge çeşitliliği eksiktir. 512 karakterlik pencereler sözcük ortasından başlayabilir. Kaynak sayısı, kaynak hakları, ayrı bağımsız test ve gerçek model görevi ölçümü hâlâ sınırlayıcıdır; bu sayılarla nihai seçim veya yayınlanabilir üstünlük iddiası yapılmaz.

## Eğitim–doğrulama benzerliği denetimi

6 Aralık'ta eski `corpus-20261204T165527Z` kümesinin eğitim ve doğrulama parçaları beş kelimelik dizilerle denetlendi. En az 10 farklı dizi içeren parçalarda dizi kümelerinin Jaccard benzerliği ölçüldü: 91 Türkçe Wikipedia doğrulama parçasının 3'ü ve 69 İngilizce parçanın 4'ü eğitimdeki en az bir parçayla 0,8 veya üzerinde benzerdi. Sekiz kısa Türkçe parça bu ölçüme uygun değildi. [Sayısal rapor](overlap-evenly-validation-20261206.json) metin içermez. Bu örtüşmeler eski karşılaştırmanın bağımsızlığına zarar verir; ölçülen benzerlik otomatik olarak belge veya telif kimliği anlamına gelmez.

Hazırlama hattına mevcut birebir ve SimHash filtrelerine ek olarak aynı 0,8 eşiği eklendi; ilk görülen kayıt tutulur. Yeni `corpus-20261206T094310Z` koşusunda bu filtre 88 kaydı ayıkladı. Bağımsız yeniden denetimde 0,8 eşiğinde eğitim–doğrulama eşleşmesi bulunmadı; 0,7 eşiğinde iki Türkçe Wikipedia parçası kaldı ve sekiz kısa parça yine ölçülemedi. [Yeni sayısal rapor](overlap-filtered-validation-20261206.json). Eşik ve ilk kaydın seçilmesi veri dağılımını etkiler; kısa, farklı anlatımlı veya başka türde benzer metinler kalabilir. Bu kontrol harici benchmark sızıntısı ya da test kümesinin bağımsızlığını kanıtlamaz.

Yeni kümede 2.825 eğitim ve 367 doğrulama örneğiyle uzak makinede eğitim tekrarlandı ([ölçüm](tokenizer-filtered-validation-20261206.json), [35 sentetik tanı örneği](tokenizer-filtered-probe-20261206.json)). Türkçe/İngilizce token/bayt sırasıyla BPE için 0,2866/0,3458, WordPiece için 0,2907/0,3493 ve Unigram için 0,3252/0,3683 oldu. WordPiece İngilizce doğrulamada bir geri dönüş hatası ve dört bilinmeyen token üretti; bu nedenle token sayısı diğerleriyle doğrudan eşdeğer bir başarı ölçüsü değildir. Küme değiştiği için eski ve yeni sayılar filtrenin tek başına etkisini ölçen kontrollü bir deney değildir. Yeni test bölümü tokenizer seçimi için kullanılmadı.

## WordPiece bayt kapsamı düzeltmesi

Önceki WordPiece sözlüğünde 256 başlangıç bayt sembolünün tümü, ancak 256 devam sembolünün yalnızca 178'i vardı. Bu eksiklik bazı Unicode dizilerinde bilinmeyen tokena yol açtı. Yeni kurulum, 256 devam sembolünü 8.000 sözlük sınırına dahil ederek ayırır ve bunların gerçek girdi metninde özel token gibi eşleşmesini engeller. Ayrıca tek ön-token uzunluğu sınırı 100'den 4.096 byte-level sembole çıkarıldı; daha uzun tek parçalar hâlâ bilinmeyen token üretebilir.

Aynı eğitim ve doğrulama dosyalarıyla yapılan [yeniden eğitimde](tokenizer-bytecomplete-validation-20261206.json) üç yöntem de 8.000 sözlük öğesine ulaştı ve 367 doğrulama parçasında bilinmeyen token veya geri dönüş hatası göstermedi. Türkçe/İngilizce token/bayt oranları WordPiece için 0,2913/0,3511; BPE için 0,2866/0,3458; Unigram için 0,3252/0,3683 oldu. [35 tanı örneğinde](tokenizer-bytecomplete-probe-20261206.json) de WordPiece kayıpsız döndü. Aynı belgelerde [eşleştirilmiş farklar](tokenizer-bytecomplete-paired-20261206.json) keşif amaçlıdır; sentetik şablonlar ve sistematik örneklem, bağımsız belge varsayımını zayıflatır. Bu çalışma model başarısını ölçmez.

İki aynı veri ve kütüphane sürümüyle yapılmış koşuda BPE dosyasının SHA-256 özeti aynıyken Unigram dosyasının özeti farklı çıktı; toplu token sayıları aynıydı. Dolayısıyla aynı ayarları yazmak birebir aynı Unigram dosyasını yeniden üretmeye henüz yetmiyor. Deneylerde üretilen tokenizer dosyasının kendisi ve özeti korunmalı; farklılığın sebebi henüz doğrulanmadı.

## Unigram tekrar üretilebilirlik araştırması

Önceki iki Unigram tokenizer'ının [ayrıntılı karşılaştırmasında](unigram-repro-original-20261206.json) her ikisi aynı 8.000 token dizgesini içeriyordu, ama bunların 136'sının ID'si farklıydı. 367 doğrulama parçasının 9'unda token ID dizisi, birinde token dizgisi bölünmesi değişti; token sayıları ve çözümlenen metinler aynıydı. Eğitim veri özeti, Python 3.14.4 ve tokenizers 0.23.2 iki koşuda aynıydı. Bunun sebebi bu ölçümle belirlenemez.

Üç ek eğitim, aynı 2.825 eğitim kaydı ve sıralanmış başlangıç alfabesiyle ayrı süreçlerde, `TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1` ayarları altında RTX bilgisayarında CPU üzerinde yapıldı. Üç dosyanın özeti yine farklıydı. İlk dosyaya karşı [ikinci](unigram-repro-single-thread-1v2-20261206.json) ve [üçüncü](unigram-repro-single-thread-1v3-20261206.json) dosyada sırasıyla 144 ve 151 tokenın ID'si farklıydı; 367 doğrulama parçasında token dizgileri, sayıları ve çözümlenen metinler bu karşılaştırmalarda aynıydı. Bu küçük gözlem farklı veri veya sürümlerde aynı sonucu garanti etmez. Tek iş parçacığı ayarı sorunu çözmedi; neden ve deterministik eğitim yolu açık araştırmadır.

7 Aralık'ta `benchmark.py`, aynı sabit korpus ve `tokenizers==0.23.2` ile Python 3.14.8'de yeniden çalıştırıldı; önceki rapor Python 3.14.4 kullanmıştı. BPE ve WordPiece dosya SHA-256'ları ve validation özetleri birebir eşleşti. Unigram dosya özeti değişti, ancak dil/kaynak başına token sayıları, bilinmeyenler ve geri dönüş ölçüleri aynı kaldı. [Yeniden üretim raporu](tokenizer-repro-20261207.json), iki sürümü ve her yöntemin özetlerini kaydeder. Unigram hash farkı tek başına model çıktısının değiştiğini göstermez; fakat yeni eğitimde önceki model embedding'leriyle kullanılacak tokenizer dosyası ayrıca sabitlenmelidir.

Üç aday tokenizer, daha önce görülmemiş ikinci bir korpus ve Wikisource tanı kümesinde Qwen2.5-0.5B tokenizer taban çizgisiyle de karşılaştırıldı ([rapor](tokenizer-repro-local-20261207.json)). BPE/WordPiece/Unigram 8.000 token; Qwen 151.665 token sözlüğü kullanıyor. Yeni korpus doğrulamasında TR token/UTF-8 bayt 0,2729/0,2780/0,3061; EN 0,3497/0,3556/0,3704; Qwen 0,3601/0,2449. Wikisource tanısında oranlar 0,3701/0,3737/0,4036; Qwen 0,3619. Hepsi bu metinlerde kayıpsız decode oldu ve adaylarda `[UNK]` görülmedi. Bu yalnızca sıkıştırma ve roundtrip ölçümüdür, kalite veya tokenizer seçimi değildir. Betik aday fit raporunu ve SHA'ları doğrular, fit eğitim metniyle doğrulama/tanı metni arasındaki birebir normalize metin kesişiminin sıfır olduğunu denetler; benzer kopyalar ve kaynak çeşitliliği bu kontrolden geçmez. Önceki `baseline_tokenizers.py` yolu PyTorch'u gereksiz yere içe aktarıyordu; tanı okuyucusu `diagnostic_io.py` içine alındı, böylece CPU ortamında tokenizer karşılaştırması çalışabiliyor.

Bu karşılaştırmanın CPU'da tekrar komutu:

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ps.transformers ps.huggingface-hub ])' --command python baseline_tokenizers.py --corpus data/corpus-20261206T192736Z --fit-corpus data/corpus-20261206T094310Z --tokenizers data/tokenizer-repro-20261207 --diagnostic data/wikisource-diagnostic-20261206T194251Z --output reports/yeniden-uretim.json
```

İki yeni ayrı süreçte yaptığım [taze tekrar](unigram-repro-fresh-20261207.json) aynı sonuca işaret ediyor: unigram token string kümeleri aynı kaldı, ancak 8.000 öğenin 142'sinin ID'si ve 2.087 tokenın skoru farklı çıktı; en büyük skor farkı 0,0078. İncelenen 367 doğrulama parçasında 8'inin token ID dizisi değişti, ama bu örnekte token string bölünmesi, token sayısı ve çözümleme aynı kaldı. `UnigramTrainer` dokümanında seed parametresi yok; [v0.23.2 kaynak kodunda](https://github.com/huggingface/tokenizers/blob/v0.23.2/tokenizers/src/models/unigram/trainer.rs) hash map kullanımı ve paralel kayan nokta hesapları görülüyor. Bunlar olası katkılar; sebep bu deneyle izole edilmedi. BPE/WordPiece birebir dosya tekrarı verirken Unigram vermedi. Bu nedenle karşılaştırma sırasında eğitilen Unigram artifact'ı saklanmalı; aynı konfigürasyonla yeniden eğitim, mevcut modelin tokenizer'ının yerine konmamalı.

7 Aralık'ta `train_unigram_repro.py` iki yeni ayrı süreçte aynı sabit train dosyası, Python 3.14.8, `tokenizers 0.23.2` ve `TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1` ile yeniden çalıştırıldı. [Yeni rapor](unigram-repro-current-pair-20261207.json) token setinin aynı, 150 tokenın ID'sinin ve 3.025 token skorunun farklı olduğunu; 367 validation örneğinin 7'sinde yalnızca ID dizisinin değiştiğini, token string bölünmesinin/sayısının ve decoded metnin aynı kaldığını gösteriyor. [`audit_unigram_repro.py`](../audit_unigram_repro.py) aynı denetimi ve skor yuvarlama tanısını ham metni yazmadan tekrar üretir. İki fit dosyasını bir ondalığa yuvarlamak ve sözlüğü token adına göre sıralamak dosya içeriğini eşitledi, fakat 38/367 validation örneğinin token bölünmesini, 3'ünün token sayısını değiştirdi. Bu nedenle skor yuvarlama kabul edilmedi; doğru model artifact'ını sabitlemenin yerini tutmuyor. Ölçüm deterministik Unigram eğitimini sağlamadı ve nedenleri izole etmedi.

### Seeded SentencePiece Unigram reproducibility

Bu tekrarlanabilirlik açığı için ayrı [SentencePiece Unigram deneyi](sentencepiece-unigram-seeded-repro-20261207.json) çalıştırıldı. SentencePiece'in güncel [eğitim seçenekleri](https://github.com/google/sentencepiece/blob/master/doc/options.md) Unigram EM için `random_seed` tanımlar ve sabit tohumun sürüm/platformlar arası kalıcı eşitlik garantisi olmadığını belirtir. Bu deneyin Nix ortamındaki `sentencepiece 0.2.1` Python binding'i `random_seed` argümanını kabul etmedi; `sentencepiece.set_random_generator_seed(42)` işleviyle, tek iş parçacığı ve sıralı girişle iki ayrı süreç eğitildi. İki `.vocab` SHA'sı ve token-ID/skor tablosu birebir aynı çıktı; `.model` dosyalarının SHA'sı, eğitim kaydındaki farklı output-prefix nedeniyle ayrıştı. Bu metadata alanını çıkaran normalize protobuf karması aynıydı. 367 validation belgesinde iki modelin ID dizileri, token stringleri, sayımları ve decode çıktıları eşleşti; bilinmeyen token/roundtrip hatası yoktu. Bu, yalnızca bu korpus, seed, sürüm ve ayar için kanıttır; HF byte-level adaylarıyla preprocessing eşit değildir, tokenizer seçimi veya model kalitesi sonucu değildir.

Deneyi tekrar etmek için `sentencepiece` ve `protobuf` içeren Nix ortamında ayrı, yeni çıktı yolları ver:

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.sentencepiece ps.protobuf ])' --command python sentencepiece_unigram_repro.py --corpus data/corpus-20261206T094310Z --output-dir data/sentencepiece-unigram-repro-rerun --report reports/sentencepiece-unigram-seeded-repro-rerun.json --seed 42
```

### Four tokenizer backend validation comparison

[Karşılaştırma raporu](tokenizer-backends-sentencepiece-validation-20261207.json), 2.825 aynı train kaydı ve 367 validation belgesi üzerinde üç Hugging Face adayıyla seeded SentencePiece Unigram'ı 8.000 parçalık sözlük sınırında ölçer. Bütün adaylarda bu örnekte bilinmeyen token ve tam geri dönüş hatası sıfırdı.

| Tokenizer | Türkçe token / bayt | Türkçe token sayısı | İngilizce token / bayt | İngilizce token sayısı |
|---|---:|---:|---:|---:|
| BPE | 0,2866 | 34.945 | 0,3458 | 10.534 |
| WordPiece | 0,2913 | 35.511 | 0,3511 | 10.696 |
| HF Unigram | 0,3252 | 39.641 | 0,3683 | 11.220 |
| SentencePiece Unigram | 0,3213 | 39.170 | 0,3656 | 11.138 |

Ölçümde bütün yöntemler aynı özgün validation dizgelerini aldı ve train/validation birebir metin kesişimi sıfırdı. Ancak HF modelleri ByteLevel kullanırken SentencePiece identity normalizer, byte fallback ve farklı whitespace/pretokenization ayarları kullandı; ayrıca SentencePiece eğitim girdisinde CR/LF boşluğa çevrildi. Bu yüzden sayılar tokenizer *pipeline*'larını karşılaştırır, algoritmaları tek başına izole etmez. Küçük ve sentetik ağırlıklı bu validation seti önceki incelemelerde de kullanıldı; sonuç model başarısı veya nihai seçim değildir.

Yeniden üretim komutu (yerel veri ve tokenizer dosyaları gerektirir):

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ps.sentencepiece ps.protobuf ])' --command python compare_tokenizer_backends.py --corpus data/corpus-20261206T094310Z --tokenizers data/tokenizer-repro-20261207 --sentencepiece-model data/sentencepiece-unigram-repro-20261207/first.model --output reports/tokenizer-backends-sentencepiece-rerun.json
```

Güncel karşılaştırmayı yeniden üretmek için iki eğitim çıktısını ayrı isimlerle alın, sonra denetim aracını çalıştırın:

```sh
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python train_unigram_repro.py --corpus data/corpus-20261206T094310Z --output /tmp/unigram-a.json
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python train_unigram_repro.py --corpus data/corpus-20261206T094310Z --output /tmp/unigram-b.json
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ])' --command python audit_unigram_repro.py --corpus data/corpus-20261206T094310Z --first /tmp/unigram-a.json --second /tmp/unigram-b.json --output /tmp/unigram-repro.json
```

Tekrar etmek için aynı korpusu ve kütüphane sürümünü kullanın, her eğitim komutunu ayrı süreçte ve farklı bir çıktı adıyla çalıştırın:

```sh
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python train_unigram_repro.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --output data/unigram-1.json
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python train_unigram_repro.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --output data/unigram-2.json
python audit_repro.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --first data/unigram-1.json --second data/unigram-2.json --output data/unigram-karsilastirma.json
```

Bir dil modeliyle ilişkili tokenizer dosyasını ve SHA-256 özetini modelle birlikte saklayın ve yüklerken doğrulayın. Aynı eğitim ayarlarıyla daha sonra üretilen farklı ID eşlemesi, model embedding'leriyle uyumlu kabul edilmemelidir. Tokenizer dosyaları eğitim verisinden parçalar içerebilir; hak ve mahremiyet kontrolü yapılmadan yayımlanmaz.

## Sentetik belge alanları ve sınırlı ön tarama

Önceki `corpus-20261206T094310Z` kümesinin 641 sentetik belge eğitim parçasından 474'ünde; 84 doğrulama parçasından 54'ünde yeni dört örüntüden en az biri bulundu ([sayısal rapor](privacy-old-validation-20261206.json)). Her parça sadece ilk eşleştiği kategoriye sayılır; kategoriler eşzamanlı bulunabilir. Kaynak sahibi belgelerin tamamının kurgu olduğunu söylüyor; bu eşleşmelerin gerçek kişi bilgisi olduğuna dair bir tespit yapılmadı. Tarama; e-posta, Türkiye cep telefonu ve numarayla birlikte etiketlenmiş T.C. kimlik/VKN biçimlerini arar, bağlamı veya numaranın geçerliliğini doğrulamaz.

Yeni koşuda bu örüntüler bütün kaynakların **seçilmiş pencerelerine** uygulandı; 734 pencere ilk eşleşmeye göre elendi. Eşleşme sayısı yanlış pozitifler içerebilir. [Tekrar taramasında](privacy-screened-validation-20261206.json) yeni eğitim ve doğrulama dosyalarında aynı örüntüler bulunmadı; bu, aynı kuralların tekrar uygulanmasıdır ve kişisel verilerden arınmış olma kanıtı değildir. Ham sayfa önbelleği filtre öncesi verileri hâlâ içerebilir. Adlar, adresler, kesilmiş veya farklı biçimlendirilmiş numaralar ve diğer hassas içerikler kaçabilir.

Yeni `corpus-20261206T095248Z` koşusu 924 eğitim, 141 doğrulama ve 87 test parçası içerir; önceki kümenin toplam 3.596 parçasına karşılık 1.152 parçada kalındı. Üç Türkçe kaynak türünü eşit baytla dengeleme, çok sayıda sentetik belgenin elenmesiyle diğer kaynakları da küçülttü. Bu filtre belge örneklerinin çeşitliliğini azaltır; yayına veya gerçek model eğitimine hazır bir küme değildir. [Yakın tekrar incelemesi](overlap-screened-validation-20261206.json) yalnızca belirli beş-kelime dizisi eşleşmelerini kapsar. Kişisel veri ve lisans risklerine ek olarak temsil, doğruluk ve bağımsız değerlendirme hâlâ incelenmelidir.

## Tokenizer başına küçük dil modeli pilotu

`corpus-20261206T095248Z` eğitim bölümünde oluşturulan üç 8.000 öğeli tokenizer için ayrı, sıfırdan başlatılmış 5.469.696 parametreli GPT-2 modelleri RTX 4060'da denendi. Aynı 100 eğitim belgesi, aynı sıra, 100 tek-belgelik optimizasyon adımı, mimari, öğrenme oranı ve tek rastgele tohum kullanıldı. Her belge başında tokenizer'ın `[UNK]` ID'si yalnızca başlangıç sembolü olarak kullanıldı; gerçek içerikte bilinmeyen ID bulunan veya üç yöntemden birinde kayıpsız dönemeyen ya da 1.023 tokenden uzun belgeler ortak örneklemden çıkarılacaktı. Bu kümede eğitim veya doğrulamadan belge çıkarılmadı. Üç model aynı 141 doğrulama belgesinde ölçüldü; test bölümünde ölçüm yapılmadı.

Değerler, başlangıç sembolünden itibaren belgenin tokenizer tarafından üretilen **tek token dizisinin** negatif log olasılığının UTF-8 bayt sayısına bölünüp bit cinsinden gösterimidir. İlk içerik tokenı dahildir, bitiş tokenı yoktur. Daha düşük değer bu ön ölçümde daha düşük model kaybıdır; alternatif token dizileri üzerinden olasılık toplamı, belge görevi başarısı veya kapsamlı dil modeli kalitesi değildir. Doğrulama hesabı ayrıca elle kaydırılmış çapraz entropiyle test edildi.

| Doğrulama kaynağı | BPE bit/bayt | WordPiece bit/bayt | Unigram bit/bayt |
|---|---:|---:|---:|
| Türkçe ansiklopedi — 31 belge | 3,530 | 3,588 | 3,506 |
| Sentetik Türkçe belgeler — 33 belge | 3,021 | 3,048 | 3,683 |
| Sentetik Türkçe diyalog — 51 belge | 2,234 | 2,241 | 2,534 |
| İngilizce ansiklopedi — 26 belge | 4,053 | 4,129 | 4,091 |

[Makine raporu](tokenizer-model-pilot-20261206.json) kaynak türüne göre sayıları, kullanılan tokenizer ve veri özetlerini kaydeder. Bu pilot tek tohumlu, çok kısa ve çoğunlukla sentetik bir veriyle yapılmıştır. Aynı belge/adım sayısı eşit hesap bütçesi değildir: eğitim tokenları BPE, WordPiece ve Unigram için sırasıyla 10.566, 10.732 ve 12.865'ti. Süreler ilk modelin donanım ısınmasını da içerdiğinden hız karşılaştırması değildir. Sentetik ve Wikipedia temelli veri gerçek evrak kullanımını temsil etmez. Sonuçlar nihai tokenizer seçimi veya makale düzeyinde üstünlük iddiası için yeterli değildir.

Tekrar çalıştırma, tam aynı veri ve tokenizer dosyalarıyla, yeni bir rapor adına yazılmalıdır:

```sh
~/mistizik/ml-env/bin/python tokenizer_lm_pilot.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --fit-corpus data/tokenizerin-egitildigi-korpus --tokenizers data/tokenizer-deneyi --output data/model-pilot-yeni.json
```

## Güncel sızıntı kontrollü CPU pilotu

Güncel yardımcılarla yapılan, tokenizer-fit metniyle birebir validasyon örtüşmesini çıkaran küçük CPU doğrulaması: [rapor](tokenizer-lm-pilot-cpu-20261207.json). Raporun 100 adım/tek tohum ölçümleri tokenizer seçimi değildir; yöntem, veri sınırlamaları ve tekrarlama komutu [TOKENIZER-PILOT.md](../TOKENIZER-PILOT.md) içinde açıklanır.

## 500 belgeli, üç tohumlu tekrar

Aynı üç tokenizer ve doğrulama dosyasıyla, her model için 500 farklı eğitim belgesi kullanılarak 42, 43 ve 44 tohumlarında üç ayrı koşu yapıldı. Bir koşuda üç model aynı belgeleri aynı sırada gördü; tohum değiştiğinde hem seçilen belge/sırası hem de model başlangıcı değişir. Her model 500 tek-belgelik adımda eğitildi; 141 doğrulama belgesi aynıdır. Önceki bölümdeki bit/bayt ölçüsü ve tüm sınırlamaları burada da geçerlidir.

| Doğrulama kaynağı | BPE ortalama (min–max) | WordPiece ortalama (min–max) | Unigram ortalama (min–max) |
|---|---:|---:|---:|
| Türkçe ansiklopedi | 3,333 (3,307–3,348) | 3,375 (3,346–3,407) | 3,332 (3,331–3,333) |
| Sentetik Türkçe belgeler | 2,418 (2,358–2,457) | 2,496 (2,450–2,542) | 3,002 (2,952–3,031) |
| Sentetik Türkçe diyalog | 1,962 (1,926–1,983) | 1,975 (1,932–2,016) | 2,133 (2,102–2,152) |
| İngilizce ansiklopedi | 3,689 (3,665–3,702) | 3,753 (3,712–3,784) | 3,708 (3,668–3,748) |

Üç gözlemin min–max aralığı güven aralığı değildir. Türkçe ansiklopedide BPE–Unigram sıralaması tohumlar arasında değişti; iki sentetik kaynakta BPE her koşuda Unigram'dan düşük kayıptaydı. Bu, gerçek Türkçe görev başarısını veya genel üstünlüğü göstermez. Örneğin 42 tohumunda modeller sırasıyla 54.879, 55.764 ve 65.146 içerik tokenı işledi; eşit belge ve adım sayısı eşit hesap anlamına gelmez. Daha büyük ve çeşitli veri, ayrı nihai test, daha çok tohum ve gerçek görev değerlendirmesi gereklidir.

[Toplu hesap](tokenizer-model-multiseed-20261206.json) ve [42](tokenizer-model-seed-42-20261206.json), [43](tokenizer-model-seed-43-20261206.json), [44](tokenizer-model-seed-44-20261206.json) koşu raporları veri, tokenizer ve kod özetleriyle verilmiştir. Yeni koşu için yukarıdaki komuta örneğin `--steps 500 --seed 42` eklenebilir; çıktı dosyası önceden bulunmamalıdır.

## Alternatif kaynak dengesi denemesi

`corpus.py --pages 20 --mix wiki50` aynı dört kaynağa, aynı pencere, filtreleme ve bölme kurallarına dayalı ayrı bir araştırma kümesi oluşturur. Her bölümde Türkçe baytların hedefi %50 ansiklopedi, %20 sentetik belge ve %30 sentetik diyalog; İngilizce hedefi Türkçe baytların dörtte biridir. Varsayılan `equal` karışımı önceki yöntemi korur. Seçim tam pencerelerle yapıldığından oranlar yaklaşıktır; karışım manifestte kaydedilir.

2026-12-06 koşusunda filtrelerden geçen aynı 4.133 pencerenin 1.901'i seçildi: 1.527 eğitim, 233 doğrulama, 141 test. Önceki eşit kaynaklı koşuda 1.152 pencere seçilmişti. Türkçe payı bölümlerde yaklaşık %80; eğitimde Türkçe kaynak payları sırasıyla %50,01, %20,00 ve %29,99 oldu. Kaynaklar ve çekilen örnekler öncekiyle aynı olduğundan bu sayı yeni bir veri kaynağı veya bağımsız değerlendirme anlamına gelmez. Oranlar bir deney tercihidir; kalite üstünlüğü kanıtlanmış değildir.

Dosya özetleri, tam tekrarlar ve bölmeler `verify_corpus.py` ile doğrulandı. [Mahremiyet taraması](privacy-wiki50-validation-20261206.json), eğitim ve doğrulamada aynı dört sınırlı örüntüyü tekrar uyguladığında eşleşme bulmadı; gerçek kişisel veri bulunmadığı anlamına gelmez. [Yakın tekrar tanısı](overlap-wiki50-validation-20261206.json), eğitim ve doğrulama arasında 0,7 ve üzeri beş-kelime Jaccard benzerliği olan iki Türkçe ansiklopedi parçası buldu; sekiz Türkçe ansiklopedi doğrulama parçası bu ölçüt için çok kısaydı. Bunlar incelenmeden doğrulama tamamen bağımsız sayılmamalıdır. Test metni bu tanılarda kullanılmadı, fakat aynı kaynaklardan geldiği için bağımsız nihai görev testi değildir. Önceki kaynak hakkı, mahremiyet ve temsil sınırlamaları devam eder; küme yayıma veya gerçek model eğitimine hazır kabul edilmez.

İki eşleşmenin puanları yaklaşık 0,75 ve 0,755'ti; her ikisi de farklı Wikipedia satırları arasındaydı. Bunun üzerine hattın beş-kelime Jaccard eşiği 0,8'den 0,7'ye indirildi ve aynı `wiki50` ayarlarıyla yeni koşu üretildi. 4.121 filtrelenmiş pencereden 1.898'i seçildi: 1.526 eğitim, 232 doğrulama, 140 test; her bölüm yaklaşık %80 Türkçe bayt içerir. İlk kaydı tutma, kaynak sırası ve eşik değişimi seçilen veri dağılımını değiştirebilir. Dosya özeti ve bölme denetimi geçti; [sınırlı mahremiyet örüntülerinin yeniden taranmasında](privacy-jaccard07-validation-20261206.json) eğitim ve doğrulamada eşleşme bulunmadı.

[Yeni eğitim–doğrulama tanısında](overlap-jaccard07-validation-20261206.json) 0,7 veya üzerinde eşleşme bulunmadı; ancak 0,6 üzerinde üç Türkçe ansiklopedi doğrulama parçası işaretlendi ve sekiz parça aynı ölçüm için çok kısaydı. Önceki koşuda [0,6 üzerindeki sayı beşti](overlap-wiki50-06-validation-20261206.json); bunların ikisi 0,7 üzerindeydi. Bu tanı yalnızca belirli sözcük dizileriyle eğitim–doğrulama karşılaştırmasıdır; tüm sızıntıları veya başka benchmarklarla örtüşmeyi bulamaz. Eşiği düşürmek farklı fakat ortak anlatım kullanan faydalı metinleri de eleyebilir. Bu iki koşudaki sonuçlar, gerçek görev kalitesi veya bağımsız test kanıtı değildir.

## Farklı kaynakta Türkçe tokenizer tanısı

### `wiki50` ve 0,7 tekrar eşiğiyle yeni tokenizer karşılaştırması

`corpus-20261206T192736Z` kümesinin 1.526 eğitim parçasından üç yeni, 8.000 öğeli byte-level tokenizer üretildi; 232 doğrulama parçasında üçünde de bilinmeyen token ve metni geri döndürme hatası sıfırdı. Aynı 485 Wikisource tanı parçasında token/UTF-8 bayt BPE için 0,3671, WordPiece için 0,3698, Unigram için 0,3962 oldu; bu **yalnızca sıkıştırma ölçüsüdür**. [Eğitim ve doğrulama özeti](tokenizer-wiki50-j07-20261206.json) ve [Wikisource tanısı](tokenizer-wiki50-j07-wikisource-probe-20261206.json) tokenizer özetlerini içerir. Ham dosyalar ve tokenizer dosyaları yerel/uzak araştırma dizinlerinde tutulur.

Aynı sabit tokenizer dosyalarıyla üç ayrı model tohumu (42, 43, 44) eğitildi. Her tohumda üç yöntem aynı rastgele seçilmiş 500 eğitim belgesini aynı sırada gördü; model mimarisi 4 katman, 256 gizli boyut ve 8.000 sözlük öğesiydi. Aşağıdaki sayılar doğrulama ve daha önce kullanılmış Wikisource tanısında ortalama bit/UTF-8 bayttır; parantez içi üç koşunun min–maks değeridir:

| Kaynak | BPE | WordPiece | Unigram |
|---|---:|---:|---:|
| Türkçe ansiklopedi | 3,058 (3,045–3,075) | 3,142 (3,122–3,167) | 3,093 (3,077–3,123) |
| Sentetik belge | 2,681 (2,586–2,736) | 2,739 (2,672–2,786) | 3,190 (3,094–3,287) |
| Sentetik diyalog | 1,947 (1,926–1,980) | 1,964 (1,954–1,983) | 2,092 (2,086–2,097) |
| İngilizce ansiklopedi | 3,667 (3,643–3,684) | 3,753 (3,683–3,805) | 3,687 (3,660–3,713) |
| Wikisource Türkçe tanısı | 3,993 (3,976–4,006) | 4,098 (4,078–4,124) | 3,998 (3,971–4,044) |

Tohum bazındaki [42](tokenizer-wiki50-j07-diagnostic-seed-42.json), [43](tokenizer-wiki50-j07-diagnostic-seed-43.json) ve [44](tokenizer-wiki50-j07-diagnostic-seed-44.json) raporları veri, tokenizer, kod özetleri ve her yöntemin işlediği farklı token sayılarını içerir. Örneğin 42 tohumunda BPE 56.989, WordPiece 58.134, Unigram 64.957 eğitim tokenı işledi: aynı belge/adım sayısı **aynı hesap bütçesi değildir**. Eski ve yeni korpus koşuları veri, filtre ve eğitim örneklemi bakımından farklıdır; farklar yalnızca yöntem değişikliğine bağlanamaz. Wikisource daha önce incelendiği için bağımsız nihai test değildir. Üç tohum min–maks aralığı güven aralığı değildir. Gerçek Türkçe belge görevlerinde, veri hakları ve mahremiyet kontrolünden geçmiş daha geniş örneklerde ve eşit hesap bütçesinde ölçüm yapılmadan tokenizer seçilmeyecek.

[Wikimedia Wikisource](https://huggingface.co/datasets/wikimedia/wikisource) `20231201.tr` yapılandırmasından, kaynağın 7.220 satırı boyunca aralıklı on sayfada 500 satır incelendi. Önceki eğitim/doğrulama pencereleri ve önceden seçilen tanı pencereleriyle normalize birebir veya beş-kelime dizisi Jaccard ≥ 0,7 eşleşmesi olanlar ve bu yöntemle ölçülemeyecek kadar kısa olanlar çıkarıldı; 485 metin penceresi kaldı. Ön tarama belirli hassas biçimlerle sınırlıdır. Kaynak SHA, korpus SHA ve seçim sayıları [manifestte](wikisource-probe-manifest-20261206.json); Viewer satırları Hub SHA'sına sabitlenmemiştir.

Önceki bölümdeki modellerle kullanılan **aynı tokenizer dosyaları**, bu 485 parçada denendi. BPE 86.063, WordPiece 86.933 ve Unigram 90.864 token üretti; 231.152 UTF-8 baytta sırasıyla 0,3723, 0,3761 ve 0,3931 token/bayttır. Üç yöntem için de bu parçalarda bilinmeyen token ve geri dönüş hatası sayısı sıfırdı. [Sayısal sonuç](wikisource-tokenizer-probe-20261206.json) ham metin içermez. Aynı yerel önbellekle tekrarlanan hazırlık aynı dosya özetini verdi; bu tekrar, Viewer'ın sürüme sabitlendiğinin veya yeni indirmede aynı satırları döndüreceğinin kanıtı değildir.

Bu, farklı bir kaynakta **yalnızca tokenizer tanısıdır**: model kalitesini ölçmez. Sistematik sayfa örneklemesi, 512 karakterlik pencereler ve kaynak türünün dil özellikleri genel Türkçeyi temsil etmez. Belirli tekrar filtresi tüm ortak metinleri veya harici benchmarklarla sızıntıyı yakalamaz; kişisel veri ve kaynak hakları temizliği kanıtlanmış değildir. Örnekler hem yerel hem uzak bilgisayarda yalnızca araştırma için saklanır; kaynakların kendi şartları değerlendirilmeden paylaşılmaz. Bu veriler de artık incelendiği için nihai bağımsız test sayılmamalıdır.

Tanı kümesini yeni bir yerel klasörde oluşturmak ve daha sonra uzak makinede değerlendirmek için:

```sh
python external_probe.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --pages 10
# Probe dosyasını GPU bilgisayarına güvenli biçimde aktardıktan sonra:
~/mistizik/ml-env/bin/python probe_tokenizers.py --models data/tokenizer-deneyi --probe data/wikisource-tani/probe.jsonl --output data/wikisource-tani-sonuc.json
```

## Wikisource üzerinde küçük model tanısı

Yukarıdaki üç 500-adımlık model deneyi aynı tohumlar, eğitim dosyaları ve tokenizer dosyalarıyla yeniden çalıştırıldı. Her model hem önceki 141 doğrulama parçasında hem de Wikisource'taki aynı 485 tanı parçasında değerlendirildi. Tanı verisi eğitimde kullanılmadı; yerel manifest ve dosya özeti, önceki eğitim/doğrulama dosyalarına karşı kontrol edildi. Üç tokenizer da 485 parçanın tamamını ortak değerlendirmeye alabildi.

| Tokenizer | Tohum 42 | Tohum 43 | Tohum 44 | Ortalama |
|---|---:|---:|---:|---:|
| BPE | 4,0584 | 4,1031 | 4,1122 | 4,0912 |
| WordPiece | 4,1248 | 4,1872 | 4,1707 | 4,1609 |
| Unigram | 4,1152 | 4,0613 | 4,0899 | 4,0888 |

Değerler önceki pilotta tarif edilen tek token dizisinin bit/bayt kaybıdır; düşük daha iyidir. BPE–Unigram sıralaması tohuma göre değişmektedir. İki yöntemin ortalamalarının yakınlığı, bu kadar küçük örnek ve üç tohumla eşdeğerlik veya üstünlük kanıtı değildir. Bu kez aynı makine ve dosyalarla tekrarlanan üç koşunun önceki doğrulama değerleri birebir aynı çıktı; farklı donanım veya yazılım sürümleri için deterministiklik garantisi yoktur. Daha önce incelenmiş ve sistematik seçilmiş Wikisource parçaları bağımsız nihai test değildir; kaynak hakları, olası örtüşmeler ve temsil sınırlamaları yukarıda geçerlidir. Belge anlama, muhasebe doğruluğu ve gerçek kullanım başarısı ölçülmedi.

Ham metin içermeyen koşu raporları: [42](wikisource-model-seed-42-20261206.json), [43](wikisource-model-seed-43-20261206.json), [44](wikisource-model-seed-44-20261206.json). Önceki model pilotu komutuna `--diagnostic data/wikisource-tani --steps 500 --seed 42` eklenerek denenebilir; bu dizinde `probe.jsonl` ve onun `manifest.json` dosyası bulunmalıdır. Program farklı korpus veya değiştirilmiş tanı dosyasını reddeder.

## Mevcut çok dilli tokenizer ile karşılaştırma

Üç aday ayrıca [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) tokenizer'ının `7ae557604adf67be50417f59c2c2f167def9a775` sürümüyle aynı metinlerde karşılaştırıldı. Adaylar 8.000, Qwen tokenizer'ı ek tokenlar dahil 151.665 sözlük öğesi içerir; eğitim verileri ve amaçları da farklıdır. Qwen dosyaları mevcut önbellekten, ağ erişimi olmadan okundu; kaynak dosyaların ve kullanılan backend'in özetleri [raporda](tokenizer-qwen-baseline-verified-20261206.json) kayıtlıdır. Qwen'in genel API'si ve ölçümde kullanılan backend'i 141 doğrulama ve 485 Wikisource belgesinde aynı token ID'lerini ve çözülmüş metni verdi.

| Tokenizer | Pilot Türkçe doğrulama — 115 belge | Pilot İngilizce doğrulama — 26 belge | Wikisource tanısı — 485 belge |
|---|---:|---:|---:|
| BPE | 0,2757 | 0,3543 | 0,3723 |
| WordPiece | 0,2787 | 0,3565 | 0,3761 |
| Unigram | 0,3255 | 0,3790 | 0,3931 |
| Qwen2.5 | 0,3863 | 0,2406 | 0,3619 |

Hücreler token/UTF-8 bayttır; metnin kayıpsız dönüşü bu örneklerin hepsinde başarılıydı. Qwen'de açık bir bilinmeyen tokenı yapılandırılmadığından rapordaki bilinmeyen sayısı sıfır yerine `null` bırakıldı. Pilot Türkçenin büyük kısmı sentetik belge/diyalogdur; Wikisource farklı türde bir kaynaktır. Sonuçlar kaynak türüne göre değişmektedir ve önceki tanı kümesi artık bağımsız nihai test değildir.

Sözlük boyutu farkı küçük model tasarımında maliyet doğurabilir: örnek olarak 256 boyutlu, FP16 ve giriş/çıkış ağırlıkları ortak tek embedding matrisinde 151.665 yerine 8.000 satır kullanmak yaklaşık 70,15 MiB fark eder. Bu yalnızca matris hesabıdır; gerçek Qwen yapılandırması, optimizer, çıktı katmanı ve diğer bellek kullanımları farklıdır. Daha az token tek başına daha iyi model, görev başarısı, eşit hesap maliyeti veya lisans uyumluluğu kanıtı değildir. Önceden eğitilmiş Qwen modeline başka tokenizer doğrudan takılamaz.

```sh
~/mistizik/ml-env/bin/python baseline_tokenizers.py --corpus data/corpus-YYYYMMDDTHHMMSSZ --tokenizers data/tokenizer-deneyi --diagnostic data/wikisource-tani --output data/qwen-karsilastirma-yeni.json
```

Komut Qwen tokenizer dosyalarının sabit sürümde yerel önbellekte bulunmasını gerektirir; model ağırlığı indirmez veya eğitmez. Ham korpus ve tokenizer dosyaları, kaynak/mahremiyet incelemesi yapılmadan yayımlanmaz.

## Katman tekrarının üç tohumlu pilotu

[Araştırma notu](../KATMAN-TEKRARI.md), üç benzersiz bloğun üç veya dokuz kez ve dokuz benzersiz bloğun dokuz kez uygulandığı küçük deneyi, önceki çalışmaları ve sınırlamaları açıklar. Tohum bazındaki raporlar: [3 blok/3 uygulama: 42](depth-pilot-shallow3-seed-42.json), [43](depth-pilot-shallow3-seed-43.json), [44](depth-pilot-shallow3-seed-44.json); [3 blok/9 uygulama: 42](depth-pilot-shared3x3-seed-42.json), [43](depth-pilot-shared3x3-seed-43.json), [44](depth-pilot-shared3x3-seed-44.json); [9 blok/9 uygulama: 42](depth-pilot-deep9-seed-42.json), [43](depth-pilot-deep9-seed-43.json), [44](depth-pilot-deep9-seed-44.json). Aynı belgeler ve tokenizer kullanıldı; eşit hesap süresi kullanılmadı. Bu deney nihai Umay mimarisini veya zekâ düzeyini belirlemez.

## Mistral NeMo 12B QLoRA fit denemesi

[Tek sentetik adım raporu](qlora-12b-fit-20261206.json): 128 token, batch 1, rank 4 q/v adaptör, RTX 4060. Adım sonlu kayıp ve değişen adaptör ağırlıklarıyla tamamlandı; 225 saniye model yükleme süresini de içerir. PyTorch tepe VRAM sayacı kart kapasitesini aştığından rapordaki sayaç fiziksel tepe olarak yorumlanmamalı; çalışma sırasındaki bir `nvidia-smi` örneği 7.881 MiB kullanım gösterdi, sürekli ölçüm alınmadı. [Güncel probe](../qlora_model_probe.py) sonraki denemede PyTorch sayacına ek olarak GPU0'ın fiziksel kullanımını 250 ms aralıkla izleyecek ve mevcut çıktı dosyasını ezmeyecek. Bu başarı kalite, eğitim hızı, 256k bağlam, uzun koşu veya 12B'nin üretim eğitimi anlamına gelmez.

Colab L4'te aynı sabitlenmiş checkpoint ile alınan [2k/4k tek-adım ölçümleri](qlora-12b-l4-short-context-20261207.json), L4'ün 4k sentetik QLoRA adımını tamamladığını ama sonunda yalnızca 0,54 GiB boş VRAM bıraktığını gösterir. Bu, 4k'nın uzun koşu için uygun baş boşluğuna sahip olduğunu kanıtlamaz; gerçek veri veya kalite denenmedi. Colab G4'teki [128k son-konum kayıp denemesi](qlora-12b-128k-rtxpro6000-20261207.json) aktivasyon offload olmadan OOM oldu; offload açıldıktan sonra tek optimizer adımı tamamlandı ([rapor](qlora-12b-128k-rtxpro6000-offload-20261207.json)), ancak yalnızca son token için loss hesaplandı ve sistem RAM'inde yalnızca 8,27 GiB boş kaldı. Sonraki [tam-token kayıp probe'u](qlora-12b-128k-rtxpro6000-full-token-20261207.json) SDPA, aktivasyon offload ve parçalı loss'a rağmen MLP ileri geçişinde OOM oldu; loss ve optimizer adımına ulaşmadı. Ayrı, kademeli [tam-token uzunluk ölçümünde](qlora-12b-full-token-lengths-20261207.json) 4k–64k tek adım geçti; 64k'da yalnızca 5,16 GiB sistem RAM'i boş kaldı. Böylece sentetik tam-token eğitim hattı 64k'ya dek kanıtlandı, 128k tam-token eğitim kanıtlanmadı. Daha düşük bağlamlı eğitim ve adaptör sonrası uzun bağlam sınaması şu anda daha gerçekçi yol; tüm ölçümler sentetik tek adım olup kaliteyi kanıtlamaz.

Yeni Colab A100 denemesinde 2k QLoRA adımı geçti; MLP'yi 512-token parçalarla checkpoint eden 128k tam-token koşu ise CPU activation offload ile host RAM'i 166,7/167,1 GiB'ye çıkarıp loss/backward aşamasına gelmeden durduruldu ([rapor](qlora-12b-a100-chunked-mlp-128k-20261207.json)). Notebook'taki ayrı bir hücre 128k giriş dizisiyle, yalnızca son hedef token için loss hesaplayıp backward ve optimizer adımını tamamladı; 645 saniye sürdü ve hücre sonu ölçümünde 5,75 GiB GPU belleği ile 8,27 GiB sistem RAM'i boştu. Bu, 128k tam-token eğitim kanıtı değildir. Başka bir hücrede 64k dizinin tüm hedef tokenları için parçalı-loss QLoRA adımı 144 saniyede geçti; hücre sonunda 5,16 GiB sistem RAM'i boş kaldı. İki sonuç da tekrarlı sentetik metinle alındı, kaliteyi kanıtlamaz. Tam-token 128k hâlâ açık hedeftir; rapordaki önceki başarısız deneme ile bu dar kapsamlı başarılar birbirinden ayrı tutuluyor.

Kaggle'daki [T4×2 BF16 kontrolü](kaggle-t4x2-bf16-20261207.json) iki kartı ve BF16 matris işlemini doğruladı; model yüklemesi veya QLoRA adımı yapılmadı. GPU oturumu testten sonra durduruldu. Bu sonuç yalnızca Kaggle'ın kısa donanım kontrolünde kullanılabildiğini gösterir; 8 GB hedefi veya eğitim kapasitesini kanıtlamaz.

### Qwen3.5-9B-Base QLoRA bellek denemesi — 7 Aralık 2026

Kaggle T4×2 ortamında yalnızca GPU0 kullanıldı. İlk keşif koşusu 7,14 GiB allocator sınırında OOM oldu; ardından koşu temizlenip 8,00 GiB tam sınıra çıkarıldı ve model revizyonu `68c46c4b3498877f3ef123c856ecfde50c39f404` olarak sabitlendi. İkinci koşuda NF4 double-quant/BF16 model yüklemesi sırasında 3,79 GiB ek tahsis isteği OOM verdi; süreç yaklaşık 7,33 GiB kullanımdaydı ve PyTorch tepe ayrılmış belleği 7,19 GiB oldu. LoRA kurulumu, forward/backward ve optimizer adımı çalışmadı. İki koşu da [raporda](kaggle-qwen35-9b-qlora-8gicap-20261207.json) ayrı tutulmuştur.

Bu, 14,56 GiB T4 üzerinde PyTorch allocator ile simüle edilmiş 8 GiB sınırdır; gerçek RTX 4060 testi değildir. Başarısız yükleme bu yazılım yolunda 9B'nin bu sınıra sığmadığını gösterir; model kalitesi veya offload/başka yükleyiciyle daha fazla bellek kullanma ihtimali hakkında sonuç çıkarmaz. Kaggle oturumunun kapalı olduğu UI'da doğrulandı.

### Qwen3.5-4B-Base parçalı-loss QLoRA sınaması — 7 Aralık 2026

Kaggle'daki aynı T4'te, 8 GiB'lik PyTorch allocator sınırı altında 4B temel model NF4 double-quant/BF16 ile yüklendi. 16-token sözlük-logit parçalarıyla sentetik tam-token causal-loss QLoRA adımları 512–2.560 token arasında geçti; 2.560 token adımı 47,43 saniye sürdü ve 7,98 GiB tepe ayrılmış bellek gördü. 3.072 ve 4.096 token OOM oldu. 1.024 tokenlık adım 64-token loss parçalarıyla OOM olurken 16-token parçalarla geçti. [Ayrıntılı kayıt](kaggle-qwen35-4b-qlora-8gicap-20261207.json).

### Qwen3.5-4B-Base 128k inference bellek denemesi — 7 Aralık 2026

Kaggle'daki T4'te, 8 GiB PyTorch allocator sınırıyla sabitlenmiş 4B NF4/BF16 modeline 131.072 sentetik token verildi; yalnızca son konumun logits'i istendi. Forward/cache oluşturma OOM oldu: süreç 8,08 GiB kullanımdayken 2 GiB ek alan istedi; tepe PyTorch tahsisi 7,22 GiB ve örneklenen GPU tepesi 8.281 MiB idi. [Rapor](kaggle-qwen35-4b-inference-128k-8gicap-20261207.json). Bu inference ölçümüdür, QLoRA eğitimi veya 12B sonucu değildir. Hata yakalandıktan sonraki temizlik satırı tanımsız `out` değişkeni nedeniyle ikincil NameError yazdı; bu satır testten sonra Kaggle taslağında düzeltildi ve OOM koşusu yeniden çalıştırılmadı. Oturum testten sonra durduruldu.

Parçalı prefill de çözüme yetmedi: 4.096-token bloklarla cache'i taşıyarak 128k forward denenince, 16,69 saniyede ek 512 MiB isteği OOM oldu; tepe PyTorch tahsisi 7,82 GiB, rezerve alan 7,92 GiB idi. `DynamicCache(offloading=True)` ile aynı blok boyunda tekrar da 16,79 saniyede ek 512 MiB isteğinde OOM oldu; offload'un bu hibrit modelde etkin çalıştığı ayrıca ölçülmedi. Üç deneme de [aynı raporda](kaggle-qwen35-4b-inference-128k-8gicap-20261207.json) tutuluyor. Kaggle oturumu bu koşudan sonra durduruldu.

Bu üç deney, 4B adayın bu yazılım yolunda 8 GiB sınır altında 128k inference yapamadığını gösterir; daha kısa bağlam sınırı aranmadı ve gerçek 8 GB kartta denenmedi. Kısa bağlamlı QLoRA adımının geçmesi, 128k kullanımın sığdığı anlamına gelmiyor. Daha küçük parçalar, KV quantization ve başka model denenmedi; daha yüksek VRAM veya ayrıca ölçülmüş bellek azaltma düzeni gerekecek.

256 tokenlık tanıda parçalı ve yerleşik loss değerleri arasındaki mutlak fark 9,54×10⁻⁷ idi; en kötü LoRA tensöründeki gradyan vektörü farkı %0,87, en düşük kosinüs benzerliği 0,999966 çıktı. Bu nedenle gradyanlar aynı sayılmıyor; yönleri yakın olsa da sıkı eşitlik kontrolü başarısız oldu. Test 4B modelle, 14,56 GiB T4 üzerinde 8 GiB allocator sınırını simüle ederek ve tekrarlı sentetik metinle yapıldı. 12B Umay, 128k bağlam, gerçek veri, eğitim verimliliği veya model kalitesi hakkında kanıt değildir. Kaggle çalışma taslağı otomatik kaydedildi ve GPU oturumu kapatıldı.

Temiz Kaggle oturumunda aynı 4B deneyi sabitlenmiş `1001bb4d826a52d1f399e183466143f4da7b741b` model revizyonuyla tekrarlandı. 8 GiB allocator sınırı altında 2.560 tokenlık, tüm hedef tokenlar için parçalı loss kullanan tek sentetik optimizer adımı geçti: 42,39 saniye; 6,78 GiB tepe ayrılmış ve 7,47 GiB tepe rezerve bellek. `nvidia-smi` örneklemesinde 7.789 MiB görüldü. [Sabit revizyonlu temiz koşu raporu](kaggle-qwen35-4b-clean-pinned-20261207.json). Bu yine 14,56 GiB T4 üzerinde sınır simülasyonudur; gerçek 8 GB kart, uzun eğitim, 12B model veya 128k bağlam kanıtı değildir. Oturum durdurulup doğrulandı.

### Dört tokenizer için sabit-token, üç tohumlu model pilotu — 7 Aralık 2026

Önceki `corpus-20261204T154601Z` koşusu aynı dört adayı üç tohumda denedi. Toplam BPB ortalamaları BPE 2,662, WordPiece 2,664, SentencePiece Unigram 3,001 ve HF Unigram 3,035'ti. Ancak ortak doğrulama yalnızca 280 kayıt içeriyordu: 7 Türkçe ansiklopedi, 111 sentetik belge, 159 sentetik diyalog ve 3 İngilizce ansiklopedi. Bu nedenle ölçü sentetik ağırlıklıdır; bu koşu yeni `wiki50` tanısıyla birleştirilmemeli ve tokenizer seçimi olarak yorumlanmamalıdır. [42](tokenizer-lm-pilot-fourway-cpu-20261207.json), [43](tokenizer-lm-pilot-fourway-seed43-20261207.json), [44](tokenizer-lm-pilot-fourway-seed44-20261207.json) ve [toplu rapor](tokenizer-lm-pilot-fourway-multiseed-20261207.json).

`wiki50` eğitim bölümündeki sabit BPE, WordPiece ve HF Unigram dosyalarına, tekrarlanabilir SentencePiece Unigram eklendi. Her aday için aynı 5.470.208 parametreli GPT-2, 100 optimizer adımı, 1.024 pozisyon ve tam 102.300 hedef tahmin tokenı kullanıldı; tohumlar 42, 43 ve 44'tü. Böylece token/hesap bütçesi önceki belge-adımı pilotlarına göre daha iyi eşleşti. Yönteme göre tüketilen kaynak metni yine farklıydı: BPE 359.585–364.556, WordPiece 354.114–358.445, HF Unigram 327.244–332.189, SentencePiece Unigram 332.273–336.457 UTF-8 bayt. Son belge paket sınırında kesildiğinden bunlar tam kaynak baytı değildir.

Model korpusunun 232 doğrulama kaydından 229'u tokenizer-fit metniyle birebir çakıştığı için çıkarıldı; geriye yalnızca üç sentetik Türkçe belge kaldı. Bu model doğrulama ölçüsü tokenizer kararı için kullanılamaz. Ayrı Wikisource tanısı 485 belge ve 231.152 UTF-8 bayttı; bu örnek daha önce incelenmişti ve nihai bağımsız test sayılmaz. Bu tanıdaki ortalama bit/UTF-8 bayt (parantez içinde tohumlar arası popülasyon standart sapması):

| Aday | Wikisource tanısı BPB, ortalama ± SD |
|---|---:|
| BPE | 3,962 ± 0,010 |
| WordPiece | 4,048 ± 0,007 |
| HF Unigram | 3,988 ± 0,023 |
| SentencePiece Unigram | 3,942 ± 0,005 |

SentencePiece Unigram bu küçük tanıda en düşük ortalamayı verdi; BPE ile fark yaklaşık 0,020 bit/bayt. Üç tohum güven aralığı değildir; sonuç algoritma üstünlüğü, genel Türkçe kalitesi veya kalıcı tokenizer seçimi kanıtı değildir. Adayların eğitim ön işleme yolları da birebir aynı değildir. Daha geniş, önceden görülmemiş ve hak/mahremiyet denetimli Türkçe metin ile gerçek morfoloji ve görev testleri gereklidir. Sayısal ve hash'li raporlar: [42](tokenizer-lm-pilot-wiki50-fourway-seed42-20261207.json), [43](tokenizer-lm-pilot-wiki50-fourway-seed43-20261207.json), [44](tokenizer-lm-pilot-wiki50-fourway-seed44-20261207.json), [toplu özet](tokenizer-lm-pilot-wiki50-fourway-multiseed-20261207.json).

Tekrar için her tohumda aynı `tokenizer_lm_pilot.py` komutu çalıştırılır; örnek olarak `--seed 42`:

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.torch ps.transformers ps.tokenizers ps.sentencepiece ])' --command python tokenizer_lm_pilot.py --corpus data/corpus-20261206T192736Z --fit-corpus data/corpus-20261206T094310Z --tokenizers data/tokenizer-repro-20261207 --sentencepiece-model data/sentencepiece-unigram-repro-20261207/first.model --sentencepiece-report reports/sentencepiece-unigram-seeded-repro-20261207.json --diagnostic data/wikisource-diagnostic-20261206T194251Z --output reports/tokenizer-lm-pilot-wiki50-fourway-seed42-reproduction.json --steps 100 --budget-mode fixed_tokens --seed 42 --device cpu
```

Tohum raporları, üretildikten sonra `summarize_tokenizer_lm_pilot.py --reports <42.json> <43.json> <44.json> --output reports/yeni-toplu-ozet.json` biçimiyle birleştirilir. Bu pilot yalnızca karşılaştırma altyapısı ve araştırma sinyalidir; veri lisansı, mahremiyet, nihai test veya 8 GB model eğitimi onayı değildir.

### Belge ve tohum eşleştirmeli tokenizer pilotu — 7 Aralık 2026

Üç sabit-token koşusu, her tokenizer için aynı küçük GPT-2'yi 100 adım ve 102.300 tahmin tokenıyla CPU'da eğitti; skorlar ham metin içermeyen [42](tokenizer-lm-pilot-wiki50-document-seed-42-20261207.json), [43](tokenizer-lm-pilot-wiki50-document-seed-43-20261207.json), [44](tokenizer-lm-pilot-wiki50-document-seed-44-20261207.json) raporlarına kaydedildi. Tüm koşuların experiment-script SHA-256 değeri aynıdır ve toplayıcı bunu zorunlu tutar. Her raporda aynı 485 Wikisource tanı belgesinin belge başına BPB listesi bulunur; metin veya belge hash'i yayımlanmaz. [Ayrı tam-eşleşme denetimi](tokenizer-wiki50-diagnostic-overlap-20261207.json), tanı belgesiyle model korpusunun ve tokenizer-fit korpusunun train/validation/test bölümleri arasında sıfır birebir normalize metin kesişimi buldu. Bu, paraphrase veya kaynak ailesi benzerliğini dışlamaz.

[Düzeltilmiş toplu rapor](tokenizer-lm-pilot-wiki50-fourway-docbootstrap-source-bytes-corrected-20261207.json), aday-BPE farkı için üç tohumu ve 485 belgeyi yeniden örnekleyen 2.000 yinelemeli hiyerarşik yüzde 95 bootstrap yüzdelik aralığını verir. Negatif fark, adayın bu tanıda daha düşük BPB ürettiğini gösterir. Önceki özet dosyası geriye dönük değiştirilmedi; oradaki `training_source_bytes_consumed_by_seed` alanı, en son doküman yalnızca kısmen tokenize edilmiş olsa da katkı veren tüm kaynak dokümanların tam UTF-8 baytlarını toplar. Düzeltilmiş rapordaki `training_source_document_bytes_touched_by_seed` da aynı üst sınır ölçüsünü açıkça adlandırır; bu değer tüketilen gerçek metin baytı değildir:

| Aday | BPE'ye göre BPB farkı | Koşullu yüzde 95 aralık | Yorum |
|---|---:|---:|---|
| SentencePiece Unigram | −0,0229 | [−0,0437; −0,0063] | Bu tanıda BPE'den daha düşük |
| HF Unigram | +0,0135 | [−0,0292; +0,0471] | Aralık sıfırı kapsıyor; yön net değil |
| WordPiece | +0,0801 | [+0,0579; +0,0959] | Bu tanıda BPE'den daha yüksek |

Aralıklar yalnızca sabit, daha önce incelenmiş bu Wikisource örneği ve üç küçük model koşusuna koşulludur; genel nüfusa veya farklı modellere aktarılabilir güven aralıkları değildir. Aday tokenizer'ların metin ön işleme yolları aynı değildir. Öte yandan sentetik ağırlıklı üç kayıtlık model-validasyon ortalaması BPE'yi daha iyi gösterdi; bu üç kayıt kıyas için yetersizdir. Bu nedenle hiçbir aday seçilmedi. Bağımsız, hak/mahremiyet incelemesi yapılmış doğal Türkçe testler ve görev başarısı karşılaştırması hâlâ gereklidir.

Tekrar üretim için üç rapordaki `seed` değerleri ve aynı `tokenizer_lm_pilot.py` komutu kullanılmalı; toplu rapor `summarize_tokenizer_lm_pilot.py --reports <42.json> <43.json> <44.json> --output reports/yeni-ozet.json` ile hesaplanır. Toplayıcı, experiment-script SHA-256 değerleri farklıysa raporları birleştirmeyi reddeder. Tanı verisinin exact overlap kontrolü `audit_tokenizer_diagnostic_overlap.py --probe data/wikisource-diagnostic-20261206T194251Z --model-corpus data/corpus-20261206T192736Z --fit-corpus data/corpus-20261206T094310Z --output reports/yeni-overlap.json` komutuyla yinelenebilir. Yardımcı testler: `python -m unittest -v test_tokenizer_lm_pilot.py test_summarize_tokenizer_lm_pilot.py test_audit_tokenizer_diagnostic_overlap.py`.

### Türkçe biçimbirim etiketli bağımsız tokenizer tanısı — UD Turkish BOUN dev

[Universal Dependencies Turkish BOUN](https://universaldependencies.org/treebanks/tr_boun/index.html) dev split'i sabit `09521f40c90904df85524b8e0b43afba6e4c7823` commit'inden alındı. Kaynak kartı CC BY-SA 4.0 beyan ediyor; veri yalnızca yerel değerlendirmede kullanıldı. **Yalnızca dev split'i** işlendi: 979 cümle, 12.289 UD sözcüğü, 82.297 UTF-8 baytı. Test split'i indirilmedi. Normalize tam cümle kesişimi, iki tokenizer-fit/model korpusundaki train/validation/test bölümlerinin tamamında sıfır bulundu.

Aynı sabit dört 8k adayın ham `# text` cümleleri üzerindeki token/bayt oranları BPE 0,2977; WordPiece 0,3016; HF Unigram 0,3152; SentencePiece Unigram 0,3251 oldu. Dördü de bu split'te sıfır bilinmeyen token ve sıfır roundtrip hatası verdi. En az üç UD biçimbirim özelliği etiketli 7.432 sözcükte ortalama parça/sözcük sırasıyla BPE 2,980; WordPiece 3,356; HF Unigram 3,211; SentencePiece Unigram 3,322 idi. Bu etiket sayısı alt-sözcüklerin gerçek morfem sınırlarıyla hizalandığını göstermez; sonuç BPE'nin bu örnekte daha iyi sıkıştırıldığına dair tanısal bir sinyaldir, genel kalite veya tokenizer seçimi değildir. Fit korpusunun lisans/mahremiyet durumu da çözülmüş değildir.

Ham cümleler ve sözcük biçimleri Git'e alınmaz; hash'ler ve özet sayımlar [rapordadır](ud-boun-tokenizer-audit-20261207.json). Tekrar üretmek için:

```sh
mkdir -p data/quarantine-ud-turkish-boun-09521f40
curl -fsSL https://raw.githubusercontent.com/UniversalDependencies/UD_Turkish-BOUN/09521f40c90904df85524b8e0b43afba6e4c7823/tr_boun-ud-dev.conllu -o data/quarantine-ud-turkish-boun-09521f40/tr_boun-ud-dev.conllu
echo 'b3531bb26337b3ef258796e6948d2c3469e71704613b9373cd87f341409e2d8d  data/quarantine-ud-turkish-boun-09521f40/tr_boun-ud-dev.conllu' | sha256sum -c -
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ps.sentencepiece ])' --command python audit_ud_tokenizers.py --output reports/yeni-ud-boun-tokenizer.json
```


### BOUN dev üzerinde aynı küçük modelle tokenizer dil-modeli pilotu

Sıkıştırma ölçüsünü model hedef kaybından ayırmak için aynı 5,47M parametreli küçük GPT-2 dört tokenizer ile ayrı ayrı eğitildi: 100 adım ve aday başına 102.300 tahmin tokenı; tohumlar 42, 43, 44. 979 BOUN dev cümlesi tanıda kullanıldı; bu tanı model/tokenizer-fit korpuslarının bütün split'lerinde sıfır normalize tam metin kesişimi verdi. 3 tohumun BOUN dev ortalama bits/byte (BPB) sonucu:

| Aday | Ortalama BPB ± tohumlar arası SD | BPE'ye göre fark | Eşleştirilmiş hiyerarşik bootstrap %95 aralığı |
|---|---:|---:|---:|
| BPE | 3,347 ± 0,014 | — | — |
| WordPiece | 3,416 ± 0,015 | +0,0892 | [+0,0341; +0,1300] |
| HF Unigram | 3,293 ± 0,006 | −0,0667 | [−0,0913; −0,0457] |
| SentencePiece Unigram | 3,308 ± 0,027 | −0,0098 | [−0,0835; +0,0587] |

HF Unigram, bu sınırlı pilotta BPE'den daha düşük BPB verdi; BPE ise aynı BOUN dev metninde en az tokenizer parçasını kullandı. BPB bootstrap aralığı yalnızca 979 cümle ve üç küçük model başlangıcına koşulludur. Eşit tahmin-token bütçesinde görülen ham eğitim baytı da adaylara göre değişti (BPE yaklaşık 360–365 KB; HF Unigram 327–332 KB; SentencePiece Unigram 332–336 KB). Küçük modeller 100 adımda; bir Umay modeli, olgunlaşmış eğitim koşusu veya hakları onaylanmış veri hattı değildir. Dolayısıyla bu bulgu BPE seçimi için gerekçe oluşturmaz; token sıkıştırması ile öğrenme kaybının farklı sıralama verebildiğini gösterir.

Tohum raporları [42](tokenizer-lm-pilot-ud-boun-dev-seed42-20261207.json), [43](tokenizer-lm-pilot-ud-boun-dev-seed43-20261207.json), [44](tokenizer-lm-pilot-ud-boun-dev-seed44-20261207.json), toplu [üç-tohum özeti](tokenizer-lm-pilot-ud-boun-dev-three-seed-20261207.json) ve [tam eşleşme taraması](ud-boun-lm-diagnostic-overlap-20261207.json) olarak saklanıyor. Ham BOUN cümleleri Git'e eklenmez; kaynak ve SHA, [tokenizer tanı raporunda](ud-boun-tokenizer-audit-20261207.json) bulunur. Aynı ortamda tekrar üretim:

```sh
python prepare_ud_diagnostic.py --output data/ud-boun-dev-diagnostic-09521f40
python audit_tokenizer_diagnostic_overlap.py --probe data/ud-boun-dev-diagnostic-09521f40 --model-corpus data/corpus-20261206T192736Z --fit-corpus data/corpus-20261206T094310Z --output reports/ud-boun-lm-diagnostic-overlap-20261207.json
for seed in 42 43 44; do
  nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.torch ps.transformers ps.tokenizers ps.sentencepiece ])' --command python tokenizer_lm_pilot.py --corpus data/corpus-20261206T192736Z --fit-corpus data/corpus-20261206T094310Z --tokenizers data/tokenizer-repro-20261207 --sentencepiece-model data/sentencepiece-unigram-repro-20261207/first.model --sentencepiece-report reports/sentencepiece-unigram-seeded-repro-20261207.json --output reports/tokenizer-lm-pilot-ud-boun-dev-seed${seed}-20261207.json --steps 100 --budget-mode fixed_tokens --seed $seed --device cpu --diagnostic data/ud-boun-dev-diagnostic-09521f40
done
python summarize_tokenizer_lm_pilot.py --reports reports/tokenizer-lm-pilot-ud-boun-dev-seed42-20261207.json reports/tokenizer-lm-pilot-ud-boun-dev-seed43-20261207.json reports/tokenizer-lm-pilot-ud-boun-dev-seed44-20261207.json --output reports/tokenizer-lm-pilot-ud-boun-dev-three-seed-20261207.json
```

## 7 Aralık korpus kalite özeti

`corpus-20261206T192736Z` kümesinin [toplu kalite denetimi](corpus-quality-audit-20261207.json), manifest ve dosya bütünlüğü denetimini geçtiğini; 1.526 eğitim, 232 doğrulama ve 140 test kaydında toplam 782.046 UTF-8 bayt bulunduğunu kaydeder. Kayıtlar kısa, örneklenmiş metin pencereleridir. Dört kaynak yapılandırması vardır; İngilizce yalnızca Wikipedia, Türkçe ise Wikipedia ile sentetik belge ve diyaloglardan oluşur.

Bu nedenle küme tokenizer ve veri hattı pilotudur; 12B ön eğitimi ya da yayın için yeterli/izinleri temizlenmiş bir korpus değildir. İnsan anlamsal kalite incelemesi, kaynak hakları, kapsamlı mahremiyet ve harici benchmark sızıntı denetimi tamamlanmadı. Sınırlı mahremiyet örüntüsü taramasında eşleşme bulunmadı; bu kişisel veri bulunmadığını kanıtlamaz. Beş-kelime örtüşme denetimi bazı Türkçe ansiklopedi parçalarını 0,6 eşiğinde işaretledi; kısa parçalar ölçülemedi. Test, aynı kaynak yapılandırmalarından geldiğinden bağımsız kaynak testi değildir.


### Büyük eğitim korpusu adayları — 7 Aralık 2026

Üç Hugging Face adayı lisans/kaynak beyanı ve aralıklı Viewer örneğiyle ön tarandı. TurkishFineWeb2-Cleaned 70,47 GB; Viewer API 422 verdiği için iki Parquet parçası indirildi ve 800 satırlık sabit tohumlu örnek alındı. Örneklerde dil/temizlik skorları yüksek, ancak sınırlı e-posta/telefon taramasında 13 sinyal görüldü. Diğer iki kaynaktaki 1.200 ve 400 başarılı örnekte de aynı sınırlı tarama eşleşmeleri çıktı. TurkishFineWeb2-Cleaned’in 203 Parquet parçasını kullanıcı sunucusundaki özel karantina alanına tek akışla indiren süreç 2026-12-06 22:01:44 UTC'de canlı doğrulandı; 18,82 GB vardı, 378,56 GB boş alan kaldı. Wget komutunda hız sınırı yoktu; 21:43:18 UTC log örneklerinde hız 8,57–12,2 MB/s aralığındaydı. 70,47 GB tam veri eğitim verisi olarak onaylanmış değildir. [TürkçeFineWeb2 örnekleme raporu](fineweb2-shard-sample-20261207.json) ham metin içermez. Bu örneklemler kalite veya mahremiyet onayı değildir. Boyut, revizyon, hata ve sınırlı tarama sayıları [raporda](source-candidate-review-20261207.json); kaynak ve lisans değerlendirmesi [KAYNAKLAR.md](../KAYNAKLAR.md) içinde. Hiçbiri eğitime eklenmedi.

Tam hash/Parquet taramasının henüz tamamlanmadığını gösteren, 7 Aralık 07:21:03 UTC tarihli [salt okunur ilerleme görüntüsü](fineweb2-audit-progress-20261207.json) ayrıca tutuluyor. Bu rapor yalnızca shard boyutlarını ve o andaki süreç durumunu kaydeder; veri bütünlüğü veya eğitim uygunluğu onayı değildir.

Tam tarama daha sonra 203/203 shard ve 63.260.614 satırda `integrity_complete` verdi ([tam rapor](fineweb2-full-audit-20261207.json)). Sınırlı tarama çok sayıda iletişim bilgisi biçimi sinyali ve yayıncı metaverisinde büyük yakın-küme oranı buldu. Rapor hiçbir ham metin saklamaz; bu sayılar kaynak hakları, kişisel veri veya eğitim uygunluğu onayı değildir. Kaynak bu nedenle karantinada kalıyor.

Daha sonraki yerel kontrolde karantina klasöründe 203 shard'ın yalnızca ikisinin bulunduğu, manifestin ise olmadığı görüldü. Bu iki shard'ın SHA-256 özetleri geçmiş tam tarama raporundaki kayıtlarla eşleşiyor; tam korpusun bu çalışma alanında şu an erişilebilir olduğunu göstermez. [Yerel kullanılabilirlik kaydı](fineweb2-local-availability-20261207.json) bu ayrımı ve 4060/depolama sunucusuna bağlantı yapılmadığını kaydeder.

8 Aralık'ta mevcut `0000` ve `0101` parçaları PyArrow ile yeniden açıldı: 617.100 satırın tümünde metin doluydu; 6.453 satır email, 2.760 satır Türk cep telefonu, 14 satır etiketli kimlik numarası ve 15 satır etiketli vergi numarası desenine eşleşti. Bir satır birden fazla desene eşleşebilir; bu sayılar yalnızca sınırlı regex taramasıdır. Bu iki parçada 474.127 kayıt yayıncı `minhash_cluster_size > 1` metaverisine, 19.819 kayıt `fasttext_clean_score < 0,8` aralığına düştü. Bu sonuç yalnızca yerelde kalan iki shard için geçerlidir; tüm 70,47 GB'a genellenemez ve kaynak karantinada kalır. Ham metin yazdırılmadı/saklanmadı; dosya hash'leri tarihli tam denetimle eşleşti. [Toplu kısmi tarama](fineweb2-current-local-shards-audit-20261208.json).

8 Aralık'ta tarihî 203/203 tam tarama dosya karmaları sabit kaynak revizyonundaki Hugging Face LFS SHA-256 değerleri ve Parquet dönüşüm ağacıyla karşılaştırıldı; 203/203 eşleşti. [Kaynak hash doğrulaması](fineweb2-source-hash-verification-20261208.json) mevcut yerel kullanılabilirliği veya eğitim iznini kanıtlamaz. Kaynak karantinada kalır.

Ek Türkçe kaynak kartı taramasında Mogan Turkish Web, tascib/turkish-instruction ve tascib/turkish-llm-dataset incelendi; kart beyanları ve üst kaynak riskleri [KAYNAKLAR.md](../KAYNAKLAR.md) ile [sayısal triage raporunda](tr-candidate-cards-20261207.json). Mogan adayından 300 satırlık, ham metni saklanmayan eşit-aralıklı örnekleme yapıldı; sonuçlar [raporda](mogan-turkish-web-sample-20261207.json). Diğer iki dosya indirilmedi ve hiçbir aday eğitim için onaylanmadı.

[Uunan/turkish-knowledge-sft](https://huggingface.co/datasets/Uunan/turkish-knowledge-sft) için sabit revizyondan 12 eşit aralıklı pencereyle 300 satır örneklendi ([rapor](turkish-knowledge-sft-sample-20261207.json)). Beş satırda kullanıcı/asistan çifti eksikti; 295 örnekte `thinking` alanı doluydu ve hedef metne katılmamalı. Basit PII örüntüsü ve pilotla birebir eşleşme bulunmadı; bunlar temiz içerik veya kalite kanıtı değildir. Sentetik kaynak, kısa örnek ve yayımlanmamış üretici modeli belirsizliği nedeniyle henüz eğitim onayı verilmedi.

[Turkish Number Words 1M](https://huggingface.co/datasets/GoktugD/turkish-number-words-1m) validation split'i sabitlenmiş Hub revizyonundan indirildi ve 10.000 kaydın tamamı bağımsız Python sayı-yazım uygulamasıyla kontrol edildi ([rapor](turkish-number-words-validation-audit-20261207.json)). 10.000/10.000 hedef eşleşti; upstream test split'ine dokunulmadı. Bu yalnızca dar, sentetik bir alt görevin etiket doğruluğudur; genel Türkçe veya model öğrenme kanıtı değildir. Validation artık bu veri denetiminde kullanıldığı için bağımsız model değerlendirmesi sayılamaz.

Denetim kodu [audit_number_words.py](../audit_number_words.py) içindedir. Sabit revizyondaki `data/validation-00000-of-00001.parquet` dosyasını [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) ile indirdikten sonra `pyarrow` ortamında kodu Parquet yolu ve boş/yeni bir `--output` rapor yolu ile çalıştırın; beklenen Parquet SHA-256 uyuşmazsa işlem durur. Kod veri üreticisini çağırmaz, yalnızca validation bölümünü okur ve ham satırları rapora çıkarmaz.

Train bölümü ayrıca sabit revizyondaki on Parquet shard'ının tamamında denetlendi ([rapor](turkish-number-words-train-audit-20261207.json)): 980.000/980.000 satır bağımsız sayı-yazım kuralıyla eşleşti; kaynak/provenance ve split hatası, yinelenen sayı/ID/parmak izi bulunmadı. Her shard için beklenen SHA-256 kodda sabittir. Revizyonun yayıncı [LICENSE](https://huggingface.co/datasets/GoktugD/turkish-number-words-1m/blob/fdec892eebeb53dfed389018f46c0b12b1d270f9/LICENSE) ve [PROVENANCE](https://huggingface.co/datasets/GoktugD/turkish-number-words-1m/blob/fdec892eebeb53dfed389018f46c0b12b1d270f9/PROVENANCE.md) dosyaları CC0-1.0 ve sentetik kural tabanlı üretim beyan ediyor. Bu, yalnızca sayıdan yazıya görevi için eğitim adayıdır; genel Türkçe, muhasebe para değerleri veya modelde öğrenme başarısı kanıtı değildir. Validation artık bağımsız benchmark olarak kullanılmamalı; upstream test split'i indirilmedi.

Tekrarlanabilir indirme ve denetim:

```sh
hf download GoktugD/turkish-number-words-1m --repo-type dataset --revision fdec892eebeb53dfed389018f46c0b12b1d270f9 --include 'data/train-*.parquet' --local-dir data/cache/turkish-number-words-1m-fdec892
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python312.withPackages (ps: [ ps.pyarrow ])' --command python audit_number_words.py --split train data/cache/turkish-number-words-1m-fdec892/data/train-*.parquet --output reports/yeni-train-denetimi.json
python -m unittest -v test_audit_number_words.py
```

Audit yalnızca toplu sayıları, fingerprint özetini ve dosya hash'lerini kaydeder; örnek metinleri rapora yazmaz. `--output` yeni bir dosya yolu olmalıdır. Ham Parquet dosyaları git dışı önbellekte kalır.

ODC-By lisansının veritabanı haklarıyla sınırlı olabileceği, tek tek sayfa içeriklerini ve mahremiyet haklarını otomatik olarak lisanslamadığı; Common Crawl şartlarının kaynak site şartlarının geçerli olabileceğini söylediği ayrıca belgelendi. Bu nedenle derleme kartındaki ODC-By etiketi tek başına model eğitimi/yayımı için izin sayılmıyor; [kaynak incelemesi](../KAYNAKLAR.md) ayrıntıları içeriyor.

### Türkçe tarih-saat veri kümesi denetimi — 7 Aralık 2026

[Train denetimi](turkish-datetime-train-audit-20261207.json), sabit revizyondaki beş Parquet parçasının hash'ini ve 490.000 satırın tamamını kontrol etti. Benzersiz ID/parmak izi/girdi, split/provenance, takvim alanları, açıkça belirtilen yıllar ve `Europe/Istanbul` UTC+03:00 hedeflerinde hata yoktu. İki doğrulanmış pilot korpusun bütün split'leriyle birebir normalize metin kesişimi sıfırdı. Buna karşın 163.333 girdide yıl belirtilmezken etiketlerin tamamı 2020; bu kayıtlar görev istemi varsayılan yıl kuralını açıkça belirtmiyorsa tam belirli hedef değildir. Train yalnızca sekiz sentetik bağlam şablonundan oluşuyor (her biri 61.250 kayıt) ve insan dil incelemesi yapılmadı; genel Türkçe yeterliliği kanıtlamaz.

[Test denetimi](turkish-datetime-test-audit-20261207-recheck.json) aynı bağımsız kontrolleri 5.000 satırın tamamında tekrarladı; 3.334 hedef açık yıla sahip, 1.666 girdide yıl yok ve hedef 2020. Test bölümü artık içerik denetiminde kullanıldı; bağımsız model benchmark'ı olarak kullanılmamalıdır. İki rapor ham metin içermez ve model puanı değildir.

Train'i tekrarlamak için sabit revizyondaki beş `train-*.parquet` parçasını, test için tek test Parquet dosyasını indirin. `audit_datetime_test.py` beklenen SHA-256'ları ve tam satır sayılarını doğrular; çıktının üstüne yazmaz. Örnek komut: `python audit_datetime_test.py --split train data/cache/turkish-datetime-normalization-500k-df5d926/data/train-*.parquet --compare-corpus data/corpus-20261204T154601Z --compare-corpus data/corpus-20261206T094310Z --output reports/<yeni-rapor>.json`. Parser ve split giriş testleri: `python -m unittest test_audit_datetime_test -v`.

## Hugging Face veri kartı ve kaynak bağı — 7 Aralık 2026

Türkçe filtresindeki 3.275 dataset kartı otomatik tarandı. Özet bayraklar: 409 olası değerlendirme açıklaması, 407 beyan edilmiş üst kaynak, 696 sentetik/üretilmiş içerik iddiası, 260 hassas alan sinyali, 238 açıklamasız kayıt ve 44 OCR/çıkarım sinyali. Beyan edilmiş repo kaynaklarından 175 yönlü kenar kuruldu; 410 serbest biçimli beyan bu grafiğe alınamadı. Olası benchmark işaretli kaynak bileşenlerinde bulunan 20 candidate içinden, kendi yönlü üst kaynak zincirinde işaret bulunan 7 kayıt ek incelemeye taşındı. Son triage sayıları 1.519 hold, 1.233 candidate ve 523 review. Tam yöntem, dosya hash'leri ve finans/belge alanından revision-pinned kart notları [raporda](hf-dataset-card-audit-20261207.json); yerel ham metaveri `data/` altında tutulur.

Bu kart taraması eğitim/yayım izni değildir. Başlıca takip adayları arasında Türkçe sentetik evrak ve muhasebe ilişkisel tabloları var; bunlardan biri yalnızca test fixture'ı olarak işaretlendi. İki finans veri kartında lisans beyanı çelişkisi görüldü. Kaynak kartları düzeyinde yapılan bu okuma satır doğruluğunu ve veri haklarını çözmez.

Ham örnek satırı rapora yazmayan alan tarayıcısı [domain_candidate_screen.py](../domain_candidate_screen.py) ve testleri [test_domain_candidate_screen.py](../test_domain_candidate_screen.py) eklendi. `python -m unittest -v test_domain_candidate_screen` geçer. İlk viewer isteği denemesi 429/501 ile durmuştu; daha sonraki kısmi tarama aşağıda.

### Türkçe sentetik evrak ve muhasebe tabloları — 7 Aralık 2026

[Ham metni saklamayan örnekleme raporu](domain-candidate-screen-20261207T1309Z.json) `moganai/turkish-synthetic-documents` için kart revizyonuyla eşleşen 6 eşit-aralıklı pencereden 60/60 benzersiz satırı inceledi. Şemada `tur`, `text`, `fields` ve QA alanları var; örneklenen satırların hepsinde Türkçe'ye özgü karakter bulundu. `text`/`fields` metinlerinin birleşik UTF-8 boyutu 340–3.308 bayt (ortanca 932); belge türleri fatura 15, dilekçe 14, fiş 13, form 13, diğer 5 olarak sayıldı. Sınırlı desen taraması 28 vergi-no, 20 e-posta, 29 cep telefonu ve 18 kimlik etiketi eşleşen satır buldu; sayılar örtüşebilir ve örneklerin sentetik biçimlerde olması gerçek kişi verisi bulunduğunu kanıtlamaz. Bu, alan doğruluğu veya izin onayı değildir.

`yhcelebi/enterprise-data` kart revizyonu başlangıçta eşleşti. Viewer'dan `invoices` (14.286.967 toplam), `invoice_lines` (27.894.959) ve `invoice_payments` (14.789.378) bölümlerinin her birinden 60 satır örneklendi; üç tablo örneğinde birebir tekrar yoktu. İncelenen schema ve örneklerde çoğunluk sayısal/ilişkisel muhasebe alanlarıydı; `invoice_lines.description` 60 satırın 6'sında Türkçe karakter içerdi ve 11–29 bayt aralığındaydı. Sınırlı PII desenleri eşleşmedi; bu temizlik kanıtı değildir. `gl_journal_lines` isteği hata verince kalan tablolar atlandı. Bu bulgu, veri kümesini Türkçe ön-eğitim korpusundan çok sentetik yapılandırılmış muhasebe görevi adayı yapıyor; bu bir çıkarımdır ve mutabakat doğruluğu ölçülmedi.

Dataset Viewer satır API'si revizyon parametresi sunmadığından Hub SHA'sını örnekleme öncesi/sonrası kontrol etmek cache içeriğinin tam o commit'e ait olduğunu kanıtlamaz. MoganAI örneğinde iki kontrol eşleşti; Enterprise Data'da başlangıç kontrolü eşleşti ancak viewer hatası sonrası son kontrol alınamadı. Ham örnek metin rapora yazılmadı; iki veri kaynağı da eğitim için onaylanmış değil.

### Turkish Structured Summarization 1.5M tam içerik denetimi — 7 Aralık 2026

Sabitleştirilmiş `8a3abeb962936ed5cada06f3c4a943f193001f3e` revizyonundaki 17 Parquet parçası (134.015.322 bayt) indirildi ve manifest boyut/SHA-256 değerleriyle doğrulandı. 1,5M satırın tamamında ID ve yeniden hesaplanan içerik fingerprint'leri benzersiz; kaynak/provenance alanları, üç cümleli belge biçimi ve kişi, şehir, kurum, nesne, konu değerlerinin belge/özette bulunması geçti (0 hata). Train'in 8, validation ve test'in 2'şer bağlam template ID'si birbirinden ayrık.

Fakat varlıkları maskeleyince her split'te hedef özet **tek yapısal şablona** indirgeniyor. Validation/test'te `split_group` 15.000 satır başına 4.320 farklı değer taşıyor; bu grup alanı konu ve template ID'yi içermez. Yayıncının kalite raporu bağımsız insan değerlendirmesi yapılmadığını belirtiyor. Dolayısıyla bu veri, yalnızca dar sentetik özetleme/iş görevi SFT adayıdır; doğal Türkçe ön-eğitimi veya gerçek belge başarısını kanıtlamaz. [Makinece okunur tam rapor](turkish-structured-summarization-content-audit-20261207.json), [yeniden üretilebilir denetim betiği](../audit_structured_summarization.py); testler `python -m unittest -v test_audit_structured_summarization` ile geçer. Ham veri Git dışındaki `data/quarantine-turkish-structured-summarization-1.5m-8a3abeb9/` dizinindedir.

### Lavoir Dialogues (Turkish) — e-Devlet ve SGK train bölümleri

[Lavoir-TR](https://huggingface.co/datasets/moganai/lavoir-dialogues-tr/tree/c3131e58f600d054d07817f39920128071057d50) kartı 57.463 sentetik konuşma, 16 iş akışı ve CC BY 4.0 bildiriyor; e-Devlet, SGK ve belediye akışları proje hedefine yakından uyuyor. Dataset Viewer 429 döndürdüğünden 8.260 train satırı doğrudan sabit `c3131e58...` Hub revizyonundaki iki JSONL dosyasından indirildi; her dosyanın LFS SHA-256 değeri ve boyutu kaydedildi. 4.108 e-Devlet ve 4.152 SGK satırında kimlik/akış/split uyumu, tekrarlar, zorunlu alanlar, mesaj yapısı ve dağılım hedefi kontrollerinin tamamı geçti; `target` olasılıkları 1'e toplandı ve `gold` değeri hedefte bulundu. Aynı revizyondaki slot önselleri ve sıralı kurallardan 8.260 satırın posterioru yeniden hesaplandı: 41.300 birim olasılığının tamamı `1e-8` toleransla eşleşti. Aynı denetim [script ile tekrarlanabilir](../audit_lavoir_posteriors.py); hash'ler [ilk raporda](lavoir-dialogues-tr-screen-20261207.json). Yeni [VOI tutarlılık denetimi](../audit_lavoir_voi_consistency.py), aynı `evidence` ve workflow içindeki tekrarlı slot değerlerini karşılaştırdı: e-Devlet'te 848, SGK'da 869 karşılaştırmanın sırasıyla 292 ve 316'sında `oracle_voi` değişiyor; en büyük aralıklar 0,784 ve 0,666. Kart ve makalenin belirttiği şema/evidence tabanlı beklenen VOI aynı evidence için aynı olmalı; bu nedenle bu alanı doğrulanmış eğitim hedefi saymıyoruz. Bu bulgu farkın hangi üretim adımından geldiğini tek başına açıklamaz; cevap simülatörünün üretim kodu veya yayıncı açıklaması gerekir. [Makinece okunur sonuç ve hash'ler](lavoir-dialogues-tr-voi-consistency-20261208.json). Sınırlı gizlilik örüntüsü eşleşmesi görülmedi. Test bölümleri indirilmedi veya train'e katılmadı. Raporlar satır metni/ID içermez; ham train dosyaları Git dışındaki karantina dizininde tutulur.

Tam konuşma durumunu NFKC+trim ile gruplayan denetim ham metin veya satır ID'si kaydetmedi. e-Devlet'te 4.108 satırdan 2.550, SGK'da 4.152 satırdan 2.543 farklı tam konuşma durumu çıktı. Tekrarlanan tam durumların 418/814'ünde ve 426/832'sinde `gold` değişiyor; **hiçbirinde `target` değişmiyor**. Yayıncı kartına göre `gold` gizli profilin gerçek birimi, `target` ise gözlenen `evidence` altında tam posteriordur; aynı görünür konuşmaya birden fazla gerçek profil düşmesi bu nedenle beklenen bir belirsizliktir, çelişkili eğitim etiketi değildir. Bu veriyi hard one-hot `gold`a indirgemek yerine olasılıklı `target`ı korumak gerekir. İlk kullanıcı mesajının farklı sonraki konuşmalarda tekrar kullanılması ayrı bir tanı olarak raporlandı; modelin girdisi tam `state` dizisidir. [Makinece okunur sonuç](lavoir-prompt-reuse-audit-20261207.json); denetim [script'i](../audit_lavoir_prompts.py) yerel ham train dosyalarını bekler. Alan anlamları [sabit yayıncı kartında](https://huggingface.co/datasets/moganai/lavoir-dialogues-tr/tree/c3131e58f600d054d07817f39920128071057d50) doğrulanmıştır.

Bu, netleştirici soru/yönlendirme davranışı için **dar bir SFT adayıdır**, genel Türkçe ön-eğitim verisi değildir. Kontroller etiket şemasının yapısını doğrular; doğal Türkçe kalitesini, kuralların gerçek e-Devlet/SGK politikasını yansıtmasını, model öğrenmesini veya gerçek kullanıcı genellemesini kanıtlamaz. Kart, bazı konuşmaların yapay ve kullanıcıların fazla işbirlikçi olabileceğini de belirtiyor. `test_zeroshot` beş eğitim dışı iş akışını içerdiğinden, daha sonra Umay için sentetik sıfır-atış soru sorma testi olarak değerlendirilebilir; gerçek dünya testi yerine geçmez. CC BY 4.0 atfı model/veri dağıtımı değerlendirilirken korunmalı.

[FISCUS workflow fixture'larının düzeltilmiş örneği](fiscus-workflow-fixture-screen-20261207T1317Z.json), test split'indeki 25/25 satırı `[0, 10, 20]` pencereleriyle, tekrar olmadan aldı. Kısa Türkçe alanları (`rationale_tr`, `event`, durum ve etki etiketleri) bulundu. Bu sentetik test verisi eğitim korpusuna değil, gerekirse harness fixture'larına uygundur; bağımsız benchmark değildir. Önceki [1313Z raporu](fiscus-workflow-fixture-screen-20261207T1313Z.json) örnekleme kodundaki küçük-split penceresi çakışması nedeniyle 30 alınan satırın 5 tekrarını içeriyordu ve geçersiz sayılmalıdır. `test_domain_candidate_screen.py`, 25 ve 60 satırlık split'lerde örnekleme sınırlarını ve kısa Türkçe alan özetini doğrular.
# İlk Türkçe SFT pilotu — 8 Aralık 2026

`Uunan/turkish-knowledge-sft` sabit `ee6e20f207a9ef9cadc10b00072c6ef2a02f9817` revizyonunun 300.366 satırı yerelde tarandı. 5.122 satır bozuk/boş şema, 666 satır e-posta/telefon örüntüsü ve 34 satır 11 haneli kimlik-benzeri örüntü nedeniyle pilot dışında bırakıldı; 34 kısa ve 1 aşırı uzun satır da elendi. Tam kaynak SHA-256'sı, sayaçlar ve seçilen 5.000/1.000 train/eval hash'leri [ham örnek içermeyen raporda](turkish-knowledge-sft-full-audit-20261208.json).

`prepare_turkish_sft.py` bu seçimi yeniden üretir; `train_umay_sft_pilot.py` Qwen3-0.6B için 4-bit olmayan FP16-LoRA pilotunu, assistant-only loss ve aynı kaynaktan 64 örnekli masked-loss karşılaştırmasını çalıştırır. Bu 12B Umay 1.0 değildir. Kaynak sentetik ve yayıncı beyanlı Apache-2.0'dır; otomatik tarama cevap doğruluğunu, dil doğallığını veya kişisel verinin tamamen yokluğunu kanıtlamaz. Ham veri ve hazırlanan metin dosyaları Git dışındaki yerel karantinada kalır.

## Umay 0.6B SFT pilot — 8 Aralık 2026

T4 üzerinde 2.000 eğitim/1.000 değerlendirme örneğiyle 250 LoRA adımı tamamlandı. Aynı kaynaklı masked cross-entropy 2,6330’dan 2,4874’e indi; ancak üç istemlik sohbet kontrolünde selamlama tutarsız, belge yanıtı tekrarlı ve çeviri yanlıştı. Kalite kapısı geçilmedi; bu ağırlıklar gerçek kullanım için uygun değil. Adapter yalnızca Colab runtime’ında üretildi, repoya konmadı ve henüz yerel diske indirilemedi. Ayrıntılar: [pilot raporu](umay-0.6b-sft-pilot-20261208.json).

Sonraki koşuların aynı sabit istemlerle hızlı ve tekrarlanabilir kontrolü için [Umay sohbet duman testi v0.1](../MODEL-EVALUASYON-PLANI.md#umay-sohbet-duman-testi-v01) eklendi. Bu, önceki üç örneklik gözleme göre kapsamı artırır; model kalite benchmark'ı değildir, otomatik kontroller yalnızca hata sinyalidir ve her örnek insan tarafından incelenmelidir. Pilot adapter Colab runtime'ı kapatıldığında kayboldu; rapor ve deney kodu depoda, ağırlıklar yok.

## Umay 0.6B yapılandırılmış belge SFT pilotu — 8 Aralık 2026

Colab T4 üzerinde `Qwen/Qwen3-0.6B` tabanına 3.000 sentetik yapılandırılmış kayıt QA örneğiyle 375 adımlık FP16-LoRA eğitimi tamamlandı (yaklaşık 24 dakika, max sequence 2.048). `TR-DocVQA-Synth` kaynağının aynı belge kimliklerinden ayrılmış 600 validation örneğinde tam/biçim-normalize cevap eşleşmesi taban modelde 213/600 (%35,5), adaptörde 596/600 (%99,33) oldu. Dört hata kaldı. Ancak train ve validation aynı açık soru şablonlarını paylaşıyor; bu sonuç yalnızca dar sentetik alan çıkarımını gösterir ve bağımsız genelleme kanıtı değildir.

Ayrı 12 örneklik otomatik sohbet duman testinde adaptör taban modelden düşük kaldı (%72,4'e karşı %75,9). Bu nedenle yayıma veya genel sohbet için hazır sayılmıyor. Model 0,6B Qwen tabanlı bir LoRA adaptörüdür; 12B Umay 1.0, bağımsız model ya da özel tokenizer değildir. T4'te örneklenen VRAM kullanımı 13.503 MiB olduğundan 8 GiB hedef doğrulanmadı. Gerçek belge, OCR, gizli benchmark, insan değerlendirmesi ve muhasebe doğruluğu sınanmadı. Tam ölçüm ve artifact SHA-256 bilgileri [raporda](umay-0.6b-docqa-sft-pilot-20261208.json).

Ağırlıklar yalnızca eski T4 Colab runtime'ında üretilmişti; paket Drive'a yüklenmemişti. Daha sonraki L4 oturumu ve yerel indirme klasörü yeniden arandığında 0.6B adapter ZIP'i bulunmadı; etkin L4 oturumunda yalnızca rapor JSON'ları mevcut. Kullanıcı belirli arşivin özel Drive'daki Umay klasörüne kopyalanmasına izin verdi, ancak mevcut kaynak dosya bulunmadığından işlem tamamlanamadı. Hedef klasörde veri paketleri var, 0.6B adapter arşivi yok. Eski hücre çıktısı runtime dosyasının hâlâ mevcut olduğuna kanıt sayılmaz.

## Marul-SFT-TR aday taraması — 8 Aralık 2026

100 konuşmanın metinsiz sayım örneği 87 çok turlu konuşma ve 16 araç kullanan konuşma gösterdi. Bütün örnek asistan iletilerinde `reasoning_content` alanı vardı; kart ayrıca Yedikule/Marul kimliği izlerini bildiriyor. Örnek, doğruluk veya gizlilik denetimi değildir ve Viewer API revizyon sabitlemesini desteklemediğinden hash belirli Hub revizyonunu kanıtlamaz. Eğitim onayı verilmedi. [Rapor](marul-sft-tr-sample-20261208.json).

## Türkçe agentic ve matematik adayı ekranı — 8 Aralık 2026

İki Türkçe adayın her birinden altı aralıklı pencerede 60 train satırı örneklendi; ham satırlar kaydedilmedi. [Function-calling](https://huggingface.co/datasets/atasoglu/turkish-function-calling-20k) kartı MIT ve 21.996 satır bildiriyor. Sabit Hub SHA'sı örnek öncesi/sonrası eşleşti; ancak Viewer satır API'si revizyonu sabitlemiyor. Yapısal denetimde 60 satırın 33'ü çağrı/şema kontrollerini geçti; 18 çağrı argümanı boş, 23 zorunlu alan eksikliği ve 3 tür uyuşmazlığı görüldü. Bu tarama anlamsal uygunluğu veya güvenliği denetlemedi; dar araç çağrısı adayı olarak kaldı, eğitime onaylanmadı. [Örnekleme raporu](agentic-math-candidate-screen-20261208.json), [yapısal denetim](function-calling-content-audit-20261208.json) ve [tekrar çalıştırılabilir denetim](../audit_function_calling_candidate.py).

[OpenR1TurkishReasoning](https://huggingface.co/datasets/Ethosoft/OpenR1TurkishReasoning) kartı Apache-2.0 ve 93.733 satır bildiriyor; 60 örneğin tümünde Türkçe özel karakter bulundu. `solution` alanının medyanı 37.475 bayt, yüzde 95 değeri 128.837 bayttı. Bu örnek uzunluğu/alan taramasıdır: matematik cevabı doğruluğu, kaynakların kullanım hakkı, kişisel veri veya benchmark sızıntısı incelenmedi. Eğitim onayı verilmedi. Sonraki adım, kaynak/lisans zinciri ve cevap doğruluğu denetlenebilir örnekleri ayırmak; bu sonuçları model eğitimi gibi sunmamaktır.


## Umay 12B QLoRA kısa pilotu — 8 Aralık 2026

Sabit `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` temel model revizyonu (`a8e82a934394c6858f5ee545fa55e1e8cc67065f`) Colab L4'te 4-bit QLoRA ile kısa bir uygulanabilirlik koşusunda çalıştı. Eğitim 5.000 train/1.000 evaluation adayının yalnızca 400/100 satırını, 25 optimizer adımını ve 2.048 token üst sınırını kullandı. Maskelenmiş assistant-token çapraz entropisi aynı kaynaklı 2.437 evaluation tokenında 1,8924'ten 1,7101'e düştü. Tepe tahsis edilmiş/rezerve VRAM 13,159/13,408 GiB oldu; bu nedenle bu koşu 8 GiB hedefini doğrulamaz.

Aynı model ve adaptörle 12 sabit geliştirme sohbet isteminde otomatik ekranların tümünü 8/12 örnek geçti; aggregate ekran oranı %82,76 ve insan incelemesi zorunludur. Yeni sohbet ölçümü 64 yeni tokenla sınırlıydı; 128k bağlam testi değildir. Kaynak sentetik; lisans Apache-2.0 olarak yayıncı kartında beyan edilmiş, ancak bağımsız lisans ve Türkçe kalite incelemesi yapılmamıştır. Sonuç genel sohbet, gerçek belge/OCR, muhasebe veya güvenli agent başarısını kanıtlamaz. Bu LoRA adaptörü tek başına model değildir; exact temel model revizyonu ve onun lisans/notices dosyaları gerekir. Umay 1.0, tokenizer karşılaştırması ve veri hakları incelemesi açık kalır.

Ham model ağırlıkları ve geçici Colab çıktıları Git'e konmaz. Pilot ölçümleri ve artefakt karması [yerel devir/deney raporunda](umay-12b-qlora-pilot-handoff-20261208.md) kayıtlıdır; 11.935.493 baytlık arşiv SHA-256: `c0c59f3254c3c4119e65d71807b20c6f6877adc4b9809cd794783ce6c48b1fe1`. Arşiv o anda Colab geçici çalışma diskinde bulunuyordu; bu Git deposunda tutulmaz.

Ardından L4 üzerinde PyTorch allocator 8 GiB'e sınırlandırılarak aynı eğitim betiği 256-token bağlamda sınandı. 363 shard yüklendi, ancak 7,93 GiB süreç kullanımı sırasında 2,50 GiB ek tahsis isteği OOM verdi; optimizer adımı gerçekleşmedi. Bu fiziksel 8 GiB kart testi değildir. Ayrıntı ve sınırlar [raporda](qlora-12b-8gib-cap-20261208.md).

Daha sonra aynı geçici Colab adapter'ı pinned taban modelle yeniden yüklenerek tek turluk Türkçe üretim doğrulandı: 25 giriş tokenı ve en çok 80 yeni tokenla L4'te yaklaşık 3 saniyede tutarlı yanıt verdi. Kaydedilmiş çok turlu notebook hücresi bir istemle çalıştırılıp ikinci girdi istemi, yanıt ve `/q` ile temiz çıkış doğrulandı. Bunlar çalıştırılabilirlik kanıtıdır; genel sohbet kalitesi veya 128k bağlamı kanıtlamaz. Tam ayrıntılar ve canlı arşiv özeti [raporda](umay-12b-interactive-smoke-20261208.md).

### Umay 12B L4 inference bağlam ölçümü — 8 Aralık 2026

Önceki 8 GiB allocator sınırı kaldırılarak aynı adapter, pinned temel model ve L4'te Transformers FP8 quantized KV cache ile sentetik prefill ölçüldü. 8k, 16k, 32k ve 40.960 giriş tokenı bir yeni token üretimiyle geçti; 40.960 denemesi 30,7 saniye ve 19,82 GiB tepe tahsis kullandı. 49.152, 65.536 ve 131.071 token OOM verdi. Bu uygulamada 32k, anlamlı VRAM payı bırakan en uzun başarılı ölçüm; 40.960 geçse de güvenli/üretim limiti sayılmamalı. Modelin mimari 131.072 pozisyon sınırı L4'te bu inference yolunun çalıştığını göstermez. Test eğitim, çok tokenlı yanıt, gerçek belge ya da uzun bağlamda cevap kalitesi ölçümü değildir. [Ham ölçüm ve hata ayrıntıları](umay-12b-l4-inference-context-20261208.json).

### Dört tokenizer için UD Turkish-PUD test tanısı — 8 Aralık 2026

Resmi UD test ağacının sabit `48492f6c7234c8b6bf31e10549b048cd5909a151` revizyonundaki 1.000 cümle dört adet 8.000 öğeli tokenizer ile karşılaştırıldı. Yerel tokenizer-fit ve model korpuslarının train/validation/test bölümlerinde normalize cümle düzeyinde birebir eşleşme bulunmadı. Her adayda cümle decode kaybı ve bilinmeyen token sıfırdı. Token/UTF-8 bayt: BPE 0,2813; WordPiece 0,2850; HF Unigram 0,2954; SentencePiece Unigram 0,2986. BPE'ye karşı 2.000 eşleştirilmiş cümle bootstrap'ında token/bayt farkı WordPiece +0,00367 [0,00292; 0,00441], HF Unigram +0,01405 [0,01246; 0,01569], SentencePiece Unigram +0,01731 [0,01539; 0,01910] oldu. Tokenizer kelime bölme oranları sırasıyla %74,28, %83,11, %74,39 ve %76,53'tü. UD FEATS sayısı alt kümelerinde çok özellikli etiketli sözcükler daha sık bölündü; FEATS morfem sınırı değildir.

PUD'nin kaynağı bu treebank'in tümünü test olarak tanımlar ve CoNLL 2017 paylaşımlı görevinde test edildiğini bildirir. Bu nedenle ölçüm yalnız tek seferlik harici tanıdır; sonucu gelecekte tokenizer ayarına/tercihine geri beslemeyin. PUD haber ve Wikipedia'dan seçilmiş, çoğunluğu başka dillerden çevrilmiş cümlelerdir; günlük Türkçe, muhasebe veya hukuk metinlerini temsil etmez. CC BY-SA 3.0 beyanlı ham veri yalnızca `data/` karantinasında kaldı, Git'e eklenmedi ve eğitimde kullanılmadı. Ölçümü aynı kurulu Nixpkgs ortamında tekrarlama komutu:

```sh
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python314.withPackages (ps: [ ps.tokenizers ps.sentencepiece ])' --command python ud_pud_tokenizer_probe.py --output reports/ud-pud-tokenizer-reproduction.json
```

Tam sayımlar ve sınırlar [raporda](ud-pud-tokenizer-test-20261208.json), kodda [`ud_pud_tokenizer_probe.py`](../ud_pud_tokenizer_probe.py); birim testleri [`test_ud_pud_tokenizer_probe.py`](../test_ud_pud_tokenizer_probe.py). Bu komut aynı Nixpkgs ortamında 8 Aralık'ta yeniden çalıştırıldı; 1.000 cümle, kaynak ve tokenizer hash'leri, tüm metrikler ve eşleştirilmiş bootstrap çıktısı mevcut raporla birebir eşleşti. Test bölümü yalnızca tek seferlik harici tanı olarak tutuldu; tokenizer ayarı veya seçimi buna göre değiştirilmedi.

Bağımsız token-sıkıştırma, TWT morfem-sınırı ve BOUN küçük-dil-modeli sonuçlarının yan yana yorumu [tokenizer pilotunda](../TOKENIZER-PILOT.md). Ölçümler farklı özellikleri ve küçük, sınırlı örnekleri kapsar; tokenizer kararı hâlâ açık.

### Umay 12B taban model–adaptör sohbet karşılaştırması — 8 Aralık 2026

Aynı 12 istem ve greedy üretimde LoRA kapalı taban model ile 25 adımlı adaptörün ikisi de 8/12 örneği otomatik ekrandan geçirdi; tekil kontroller taban için 25/29, adaptör için 24/29 oldu. Ön nitel inceleme, bir yanıtın Türkçe çekim yüzünden yanlış işaretlendiğini ve bir yanıtın anlatım kusurunun kaçtığını gösteriyor; güvenli tutar çelişkisi kontrolünde adaptör taban modelden kötü davrandı. Bu inceleme insan değerlendirmesi değildir ve küçük geliştirme duman testi kalite/üstünlük kanıtı sayılmaz. Değiştirilmemiş v0.1 puanları, dosya karmaları ve sınırlamalar [eşleştirilmiş raporda](umay-12b-chat-paired-triage-20261208.md); ham model çıktıları geçici Colab'da kaldı.

### Qwen3.5-4B pinned QLoRA 7.75 GiB kısa adım sınaması — 8 Aralık 2026

Kaggle T4×2 oturumunda GPU0'da PyTorch allocator 7,75 GiB'e sınırlandı; sabit `1001bb4d826a52d1f399e183466143f4da7b741b` revision'lı `Qwen/Qwen3.5-4B-Base`, NF4/double-quant, BF16 compute, SDPA, gradient checkpointing ve rank-4 LoRA ile yüklendi. Tam-vocabulary model loss'u, 128 sentetik token için tek AdamW adımında geçti: loss 0,7012; 2.129.920 eğitilebilir parametre; tepe tahsis/rezervasyon 7,64/7,71 GiB ve 5,23 saniye. Aynı ayarda 256 token, `forward loss` aşamasında 46 MiB ek alan isteyip OOM verdi. [Tam rapor](kaggle-qwen35-4b-qlora-pinned-7.75gib-20261208.json) ve [yeniden üretim betiği](../kaggle_qwen35_4b_qlora_smoke.py).

Bu 14,56 GiB T4'te allocator simülasyonudur; fiziksel RTX 4060, uzun eğitim, kalite, gerçek veriyle öğrenme veya 12B sınaması değildir. Sentetik input'un tüm tokenları loss'a katılmıştır; bu sohbet SFT'si değildir. Önceki, özel 16-token vocabulary-chunked loss denemesi 8 GiB sınırında 2.560 tokena kadar ulaşmıştı; bu sonuç tam-logit loss uygulamasına özgüdür. Kaggle GPU oturumu durduruldu ve arayüzde kapalı olduğu doğrulandı. Betik Kaggle'da çalıştırılan hücrenin sabit revision ve ayarlarını yeniden kurar; GPU'da bu yeni dosya ayrıca çalıştırılmadı.

### Qwen3.5-4B 2k parçalı-loss QLoRA sınaması — 8 Aralık 2026

Aynı pinned model revizyonu ve 7,75 GiB sınırında 2.048-token tam-logit loss ileri geçişte OOM verdi; 16-token vocabulary-logit parçalarını checkpoint ederek yapılan tek sentetik optimizer adımı geçti: 28,21 saniye, 6,12 GiB tepe tahsis ve 6,54 GiB tepe rezervasyon. [Ölçüm](kaggle-qwen35-4b-qlora-chunked-loss-7.75gib-20261208.json). Tek adım kapasite/kalite ya da gerçek RTX 4060 kanıtı değildir. Yeni kod yolu [`kaggle_qwen35_4b_qlora_smoke.py`](../kaggle_qwen35_4b_qlora_smoke.py) içinde `--loss-chunk-tokens 16` ile yeniden kurulabilir. 4.096-token adım denemesi yeni Kaggle oturumunda `bitsandbytes` algılanmadığı için model yüklemeden durdu; Kaggle GPU oturumu ardından kapatıldı.

### Recurrent-depth tasarım araştırması — 8 Aralık 2026

Katmanları döngüyle tekrar kullanmak saklanan parametre sayısını düşürüp inference hesabını artırabilir; fakat eşit compute altında yoğun döngülü modellerin standart modele göre geride kalabildiği, tekrarlı geçiş başına kazanımın bire bir yeni katman eşdeğeri olmadığı ve residual ölçekleme/routing tasarımının önemli olduğu yeni çalışmalarla birlikte değerlendirildi. Şimdilik Mistral-Nemo QLoRA pilotu değişmeden referans tutuluyor; loop, loop + depth-wise LoRA ve ardından sparse-MoE ancak eşit FLOP/token bütçeli ayrı bir ablation olarak ele alınmalı. Türkçe belirsizlik tetiklemeli ek geçiş fikri yalnızca test hipotezidir; yeni yöntem veya sonuç iddiası değildir. [Kaynakların özeti, 8-GiB çıkarımları ve deney kapısı](recurrent-depth-umay-design-note-20261208.md).
