# Veri ön incelemesi — 4 Aralık 2026

## Kapsam ve sınırlamalar

Hugging Face Türkçe etiketli 3.231 kayıt, yalnızca eldeki metaveri üzerinden `triage.py` ile sınıflandırıldı: 1.554 aday, 302 ek inceleme, 1.375 bekletilen. Bayraklar örtüşür: lisans belirsiz 838, olası benchmark 296, erişim kısıtlı 189, kısıtlı lisans 242. Bunlar **izin veya kalite kararı değildir**. Kişisel veri, kaynak hakları, benchmark örtüşmesi ve örnek içeriği henüz bütün kümelerde kontrol edilmedi. Dil, modalite ve lisans etiketleri yanlış/eksik olabilir. Otomatik kurallar güvenli listedeki bütün benchmarkları yakalayamaz ve hatalı işaretleyebilir.

`data/adaylar.csv` kaynakların tamamını, sınıflandırmayı ve bayrakları içerir. İndirilen örnekler eğitim için onaylanmamıştır; ham içerik Git dışında tutulur. Yeniden yayımlanan ve aynı kök veriyle oluşturulan kümeler bağımsız kaynak sayılmaz.

## İncelenen başlangıç adayları

| Kaynak | Olası rolü | Bulgular ve açık işler |
|---|---|---|
| [Türkçe FineWeb2 Cleaned](https://huggingface.co/datasets/moganai/turkishfineweb2-cleaned) | Genel Türkçe metin | 203 shard / 70,47 GB indirildi ve 63.260.614 satırlık yapısal tarama tamamlandı. Sınırlı taramada çok sayıda e-posta/telefon biçimi sinyali görüldüğü için karantinada; bu sayılar doğrulanmış kişisel veri sayısı değildir. ODC-By kart beyanı ham upstream sayfa haklarını kanıtlamaz. Ayrıntı ve açık riskler aşağıda. |
| [Türkçe sentetik belgeler](https://huggingface.co/datasets/moganai/turkish-synthetic-documents) | Fiş, fatura ve resmî belge dili | Kart CC BY 4.0 ve sentetik 200 bin belge bildiriyor. İlk 10 metin yerel incelenmek üzere alındı; alan doğruluğu ve kişisel veri iddiaları doğrulanmadı. Görseller indirilmedi. |
| [VeriPazarı arşivi](https://huggingface.co/datasets/veripazari/turkish-synthetic-documents) | Aynı sentetik belge kaynağının aynası | Kart orijinalin MoganAI olduğunu söylüyor. Tekrarı eğitim havuzuna katmamak için aynı kök kaynak olarak işaretlenmeli. |
| [ForumSohbetleri](https://huggingface.co/datasets/turkish-nlp-suite/ForumSohbetleri) | Günlük Türkçe adayı | Kart ve önizlemede gerçek forum bağlantıları var. Kaynak hakları ve kişisel veri riski incelenmeden eğitime veya yayıma alınmamalı. |
| [Turkish corpus 100B](https://huggingface.co/datasets/hasankursun/turkish-corpus-100b) | Büyük Türkçe derlem | Kart Apache-2.0 etiketi gösterse de önizleme FineWeb-2 kaynaklı web sayfaları gösteriyor. Üst kaynakla örtüşme ve içerik hakları araştırılmalı. |

Bu bölüm 4 Aralık'taki ilk ön incelemeyi anlatır. Daha sonra küçük, dengeli pilot bölümler oluşturuldu ve tokenizer deneyleri uzak RTX 4060 bilgisayarında yapıldı. Bu kaynaklar özellikle seçilmiş birkaç ön örnektir; en iyi veya tüm adayları temsil ettikleri iddia edilmez.

## Tokenizer için başlangıç kaynakları

- [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia): Türkçe ve İngilizce `20231101` sürüm konfigürasyonları. Dataset kartındaki lisans etiketleri CC BY-SA 3.0 ve GFDL; kaynak şartları ve atıflar belge düzeyinde ayrıca değerlendirilmelidir.
- [MoganAI Turkish Synthetic Documents](https://huggingface.co/datasets/moganai/turkish-synthetic-documents): sentetik belge metinleri, kartta CC BY 4.0. Fiş ve fatura çeşitlerine ait kurgu verinin doğruluğu ve gerçek hayata benzerliği bağımsız doğrulanmamıştır.
- [Turkish Daily Dialogues 5K](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k): sentetik günlük diyaloglar, kartta CC BY 4.0. Üreticinin train/validation/test ayrımı korunur. Sentetik metin gerçek konuşmaların yerine temsil edici bir örneklem sayılamaz.

`corpus.py` bu kaynakları kullanır. Veri ve tokenizer çıktıları `data/` altında yerel kalır. Kaynak kartlarında verilen iddialar bağımsız hukuki inceleme anlamına gelmez. Özellikle forumlar ve genel web kaynakları, kişisel veri ve kaynak hakları araştırılmadan başlangıç kümesine katılmaz. Kaynak depo SHA'ları koşu öncesi/sonrası kaydedilir; satır sunucusu sürüme sabitli olmadığı için bunlar kesin içerik sabitlemesi değildir. Satırların kaynağı, URL'si varsa, bölüm bilgisi, lisans etiketi ve normalize içerik özeti her kayıtta tutulur.

## Genişletilmiş kart taraması

4 Aralık 2026 tarihli sonraki taramada API 3.232 Türkçe etiketli kayıt döndürdü; önceki envanter 3.231 idi. `audit_cards.py` herkese açık kart metaverisini ve API'nin döndürdüğü, en fazla 1.500 karakterlik açıklamaları taradı. Bu kuralların son uygulamasında **1.238 aday**, **490 ek inceleme** ve **1.504 bekletilen** kayıt var. Açıklamada olası benchmark sinyali görülenler bekletilir; hassas içerik sinyali veya açıklama eksikliği bulunan adaylar ek incelemeye alınır. Sinyaller bağlamı anlamadığı için yanlış pozitif ve yanlış negatif üretebilir.

Ayrıca 406 kayıtta belirtilmiş üst kaynak, 524 açıklamada sentetik/üretilmiş içerik ifadesi, 177 açıklamada hassas içeriğe ilişkin ifade, 404 açıklamada olası değerlendirme ifadesi ve 238 kayıtta boş açıklama işaretlendi. Bu sayılar birbirleriyle örtüşür. Sinyal, kaynağın gerçekten riskli veya temiz olduğunu kanıtlamaz; kartta “kişisel veri yok” yazması bile işaret oluşturabilir. Yerel ayrıntılı sonuç `data/kart-denetimi-20261204T154928Z-v3.jsonl` dosyasındadır; kaynakların tamamının satırları veya eksiksiz dataset kartları incelenmemiştir.

## Kaynak beyanları ve dağıtım öncesi açıklar — 6 Aralık

- [MoganAI kartı](https://huggingface.co/datasets/moganai/turkish-synthetic-documents), belgelerin ve içeriklerinin sentetik olduğunu ve gerçek kişi veya işletme kaydı içermediğini **beyan eder**; CC BY 4.0 belirtir ve MoganAI, Turkish Synthetic Documents, 2026 olarak atıf ister. Örneklerde gerçeğe benzeyen kimlik, vergi numarası ve iletişim alanları vardır; bu biçimler tek başına gerçek kişisel veri kanıtı değildir. İsim ve numaraların kazara gerçek bilgilerle örtüşmesi veya eğitimde ezberlenmesi ayrıca değerlendirilmelidir.
- [Diyalog kartı](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k) sentetik veriler ve CC BY 4.0 bildirir. Bu bilgiler üretici beyanıdır; kaynak hakları, kalite ve olası ezberlenme bağımsız doğrulanmış değildir.
- [Wikipedia kümesi kartı](https://huggingface.co/datasets/wikimedia/wikipedia), CC BY-SA 3.0 ve GFDL etiketleri gösterir ve bazı metinlerin yalnızca Creative Commons altında bulunabileceğini belirtir. Maddelerin kaynak ve katkıcı atıfları ile ilgili sürüm/istisnalar ayrıca değerlendirilmelidir. Yerel satırlardaki URL tek başına tüm hak ve atıf gerekliliklerini kanıtlamaz.
- [CC BY 4.0 lisans metni](https://creativecommons.org/licenses/by/4.0/legalcode.en), lisanslanan materyalin paylaşımında uygun atıf, lisans bağlantısı ve değişiklik bildirimi şartlarını belirtir; kişilik/mahremiyet gibi hakları tek başına lisanslamaz. [CC'nin AI eğitimine ilişkin açıklaması](https://creativecommons.org/wp-content/uploads/2025/05/Using-CC-licensed-Works-for-AI-Training.pdf), eğitim bağlamında koşulların kullanım türüne göre değerlendirilmesi gerektiğini gösterir.

Kart etiketi kaynak sahibinin bütün içerik için gerekli yetkiye sahip olduğunun kanıtı değildir. Özellikle Wikipedia metinlerinden üretilen tokenizer veya ağırlıkların özel Mistizik lisansıyla dağıtımı ve kaynak atfının yeterliliği burada kesinleştirilmedi; somut dağıtım biçimiyle uzman incelemesine açıktır. Eğitim kümesi, tokenizer ve ağırlıkları ayrı eserler olarak değerlendirilmelidir. Mevcut rapor bir lisans onayı değildir.

## Sınırlı satır önizlemesi

Önceki aday sıralamasından 40 kaynağın ilk train konfigürasyonu ve en fazla 10 satırı için sütunlar ve basit metin sinyalleri incelendi; 39 kaynağa ulaşıldı, birinde servis hatası oluştu ve 38 kaynakta 40 karakterden uzun metin tespit edildi. Önizleme ham içerikleri ayrı olarak kaydedilmedi; sadece sayısal ve yapısal özetler `data/icerik-onizleme.jsonl` içindedir. Basit e-posta/Türkiye cep telefonu örüntülerine eşleşme olmaması kişisel veri bulunmadığını göstermez. 40 küme tüm adayları temsil etmez ve hiçbiri sırf bu kontrolle eğitime onaylanmış sayılmaz.

Önizleme listesinde `Atilla00/truthful_qa_tr` ve `AtlasPolat/yks2024` olası değerlendirme kaynakları görüldü; bu bulgudan sonra isim filtresi genişletildi ve güncel v3 kart taramasında bekletildiler. Diğer değerlendirme kümelerinin de kaçabileceği unutulmamalıdır.

## Türkçe kaynak seçimi düzeltmesi ve üç yeni önizleme — 6 Aralık

Önizleme aracı daha önce çok dilli bir veri kümesinin ilk train konfigürasyonunu seçiyordu; bu konfigürasyon Türkçe olmayabilirdi. Yeni sürüm açık `tr` veya `tur_Latn` son ekini tercih eder; bulamazsa ilk train konfigürasyonunu `first_train_unverified_language` olarak etiketler. Yeni sonuçlar eski sonuçların yanında ayrı dosyaya kaydedilir. Bu seçim tek başına dil tespiti değildir. Eski 40 kaynaklık inceleme bu düzeltmeyle yapılmadı ve geriye dönük olarak Türkçe örnek incelemesi sayılmamalı.

Üç kaynağın ilk 10 train satırının yalnızca şema ve sayısal sinyalleri [raporlandı](reports/source-preview-20261206.json); ham metin rapora yazılmadı. Hub SHA'ları gözlemlenen depo durumudur, Viewer satırlarının bu sürüme sabitlenmesi değildir. İlk satırlar bütün kaynağı temsil etmez; işaretlenenlerin hiçbiri henüz eğitim veya yayın için onaylı değildir.

| Kaynak | Gözlem ve sonraki karar |
|---|---|
| [Wikisource](https://huggingface.co/datasets/wikimedia/wikisource) | `20231201.tr` seçildi; `id`, URL, başlık ve metin alanları var. Kart CC BY-SA 3.0/GFDL etiketleri taşıyor. Eser, baskı/çeviri ve katkı hakları belge bazında değerlendirilmeden eklenmemeli; tarihî dil modern günlük Türkçeyi tek başına temsil etmez. |
| [TurkishFineweb2-Cleaned](https://huggingface.co/datasets/moganai/turkishfineweb2-cleaned) | Varsayılan yapılandırma adı dil belirtmiyor; kart Türkçe FineWeb-2/Common Crawl türevi ve ODC-By beyan ediyor. Metin, URL ve kalite alanları var. Web sayfalarının içerik hakları, kişisel veri, Wikipedia ile örtüşme ve değerlendirme sızıntısı belirsiz. Veri tabanı etiketi her sayfanın yeniden dağıtım hakkını kanıtlamaz. |
| [emreisik/news](https://huggingface.co/datasets/emreisik/news) | Varsayılan yapılandırma ve yalnızca `text` alanı var; BSD etiketi görülüyor. Görünür örnekler haber biçiminde hiciv içeriyor; kaynak ve hak sahipliği yeterince belgelenmediğinden gerçek haber veya güvenilir idari bilgi sayılmamalı ve bekletilmeli. |

İlk 10 satırda taranan metin alanlarında dört sınırlı hassas örüntüden eşleşme çıkmaması kaynakların güvenli olduğunu göstermez. `privacy_pattern_hits` metin alanları sayısıdır; belge veya gerçek kişisel veri sayısı değildir. Otomatik kontroller gerçek kişi bilgisi, telif hakkı, benchmark sızıntısı ve dil doğruluğu için kapsamlı inceleme yerine geçmez.

Eski kart metaverisi puanına göre ilk 100 aday için düzeltilmiş araçla yeni tarama tamamlandı: 98 kaynağın ilk train konfigürasyonuna ulaşıldı, iki kaynakta hata oluştu; toplam 971 satır önizlendi. Ulaşılan 98 kaynağın tamamında açıkça adlandırılmış bir Türkçe konfigürasyonu seçilemedi ve ilk train konfigürasyonunun dili doğrulanmamış olarak işaretlendi. 96 kaynakta en az 40 karakterlik bir metin alanı, iki kaynakta en az bir basit örüntü eşleşmesi görüldü. [Toplu rapor](reports/source-scan-v2-100-20261206.json) ham metin içermez; ayrıntılı özet yerelde `data/icerik-onizleme-v2.jsonl` dosyasındadır. Bu çalışma 100 önceden seçilmiş adayın ilk satırlarıyla sınırlıdır; 3.000'den fazla kaynağın içerik denetimi veya bu adaylara izin verildiği anlamına gelmez.

## Sürüm bilgisiyle ilk 200 adayın önizlemesi

Yeni v3 önizleme, her kaydı kullanılan kart envanterinin özetiyle ilişkilendirir ve kaynak Hub SHA'sını önizleme öncesi/sonrası gözlemler. İki SHA farklıysa önizlemeyi hata sayar; yine de Dataset Viewer içeriği gözlemlenen SHA'ya sabitlenmediğinden bu, tam kaynak sürümü doğrulaması değildir. Lisans etiketleri eski envanter beyanından gelir; güncel lisans veya hak onayı olarak kullanılmamalıdır. Başarılı kayıtlar aynı envanter için korunur, başarısızlar sonraki çalıştırmada yeniden denenir; farklı envanter dosyası ayrı sonuç sayılır.

Eski sıralamadaki ilk 200 adaya ait 208 girişimden, başarısızlar bir kez daha denendikten sonra **192 kaynağın toplam 1.908 satırı** önizlendi; 8 kaynak hata verdi. Bunların altısında görünür train bölümü bulunamadı, ikisinde sunucu hatası alındı. Erişilen 192 kaynağın hiçbirinde adı açıkça Türkçe olan train konfigürasyonu seçilemedi; ilk konfigürasyonun dili doğrulanmamış olarak işaretlendi. İki kaynağın Hub SHA'sı eski envanterdekinden farklıydı. 14 kaynakta basit hassas örüntülerden en az biri görüldü; bu sayı gerçek kişisel veri tespiti değildir. [Toplu rapor](reports/source-scan-v3-200-20261206.json) ham metin içermez; ayrıntılı sonuçlar yerelde kalır. İlk satırlar temsili değildir ve bu 200 adayın hiçbiri yalnızca bu sonuçla eğitim veya dağıtım için onaylanmaz.

## Genişletilmiş önizleme ve hız sınırı

İki çalışanla 1.238 adayı tarama girişimi sırasında Hugging Face HTTP 429 hız sınırı döndürdü; istekleri sürdürmemek için koşu sonlandırıldı. Son denemeler üzerinden **715 farklı adayda** kayıt oluştu: 678 başarılı önizleme, 37 hata ve henüz hiç denenmemiş 523 aday. Başarılı önizlemelerde toplam 6.470 satıra bakıldı. Dokuz kaynağın gözlemlenen Hub SHA'sı eski envanterden farklı, 34 kaynakta en az bir basit hassas örüntü sinyali vardı. Bunlar doğrulanmış güncel lisans veya gerçek kişisel veri tespiti değildir.

[Toplu özet](reports/source-scan-v3-rate-limit-20261206.json), hata kategorilerini ve birbirleriyle örtüşebilen alan adı sinyallerini içerir; kaynak kimliği veya ham metin içermez. 187 başarılı önizlemede üst düzey `text`, `content` veya `document`; 119'unda konuşma alanı ve 87'sinde `instruction` alanı görüldü. Alan ismi, kümenin içeriği veya eğitim için uygunluğu hakkında kesin karar değildir. Bu kısmi sonuç ilk 1.238 adayı tamamlamaz ve 3.232 kaynağın bütününün içerik incelemesi değildir.

Tarayıcı, bu olayın ardından ilk HTTP 429 yanıtında kuyruktaki yeni istekleri iptal edip 2 çıkış koduyla duracak şekilde değiştirildi; o anda başlamış bir istek tamamlanabilir. Daha sonra sağlayıcının bekleme süresi dolduğunda aynı envanter ve çıktı dosyasıyla devam edilebilir; başarılı kayıtlar yeniden indirilmez, hatalılar yeniden denenir. İlk 10 satırın seçildiği, kaynak ve lisans etiketlerinin ayrıca denetlenmesi gerektiği sınırlamaları devam eder.

## Aday listesinin tamamına önizleme girişimi

Sağlayıcının bildirdiği 66 ve ardından 42 saniyelik bekleme süreleri gözetilerek tarama sürdürüldü. Eski envanterde `candidate` işaretli **1.238 kaynağın tamamına en az bir girişim** yapıldı: 1.148 kaynaktan toplam 11.129 satırlık önizleme alındı; 90 kaynak son denemesinde hata verdi. Son hata durumları 66 görünür train bölümü yok, 21 HTTP 501, 2 HTTP 500 ve önceki 1 HTTP 429 olarak kaydedildi. Bu hatalar çözülmüş veya içerikleri incelenmiş değildir.

Başarılı önizlemelerin 97'sinde açıkça Türkçe adlı yapılandırma seçildi; 1.051'inde ilk train yapılandırmasının dili adından doğrulanamadı. 15 kaynağın Hub SHA'sı eski envanterden farklıydı. 75 kaynakta basit hassas örüntülerden en az biri görüldü; bu gerçek kişisel veri tespiti değildir. Örtüşebilen üst düzey alan adı sinyalleri ve bütün sayılar [toplu raporda](reports/source-scan-v3-complete-20261206.json) bulunur. Ham metinler ve kaynak bazlı önizleme günlükleri yerel kalır.

Bu çalışma yalnızca 3.232 eski envanter kaydından otomatik olarak aday işaretlenen 1.238'ini kapsar; diğer `review` ve `hold` kayıtları bu önizlemenin dışında kaldı. İlk satırlar temsili değildir, kaynakların tamamı indirilmedi ve hiçbir kaynak bu işlemle hakları veya içeriği bakımından eğitim/yayım için onaylanmadı. Hatalı kayıtlar istenirse varsayılan komutla tekrar denenebilir; `--skip-errors` daha önce denenmiş hataları atlayıp henüz denenmemiş adaylara odaklanır.

## Kart etiketlerinin yeniden değerlendirilmesi

Eski kart taraması, açıklamayı incelese de `machine-translation`, `synthetic`, `legal` ve `ocr` gibi bazı etiketleri ayrı sinyal olarak kullanmıyordu. Aynı 3.232 kayıt ağ isteği yapılmadan yeniden sınıflandırıldı: 158 kayda yeni sentetik/üretim, 77 kayda hassas alan ve 44 kayda OCR/çıkarım sinyali eklendi; sinyaller örtüşebilir. Yirmi kayıt `candidate` durumundan `review` durumuna geçti. Yeni toplamlar 1.218 aday, 510 inceleme ve 1.504 bekletilendir. [Özet ve dosya özetleri](reports/source-tag-refinement-20261206.json) içerik veya hak onayı değildir.

Örneğin [Kitaplar-TR](https://huggingface.co/datasets/crudfab/kitaplar-tr) kartı, kaynak kitapların İngilizceden makineyle çevrildiğini ve telif süzgecinin her ülkede garanti vermediğini belirtiyor; [VeriPazarı arşivi](https://huggingface.co/datasets/veripazari/kitaplar-tr) aynı kök kaynağı işaret ediyor. [EPDK korpusu](https://huggingface.co/datasets/ogulcanakca/epdk_corpus) kartında resmî metinlerden çıkarım ve model destekli OCR anlatılıyor; doğruluk ve belge kökeni ayrı incelenmeli. [Ethosoft korpusu](https://huggingface.co/datasets/Ethosoft/Turkish_corpus) farklı üst kaynaklardan derlendiğini ve onların koşullarının gözden geçirilmesi gerektiğini belirtiyor. Bunlar kullanım izni veya kalite kararı değildir.

Yeni v4 envanter yerelde tutulur. Yukarıdaki 1.238 adayın önizlemesi v3 envanter özetine bağlıdır; v4 için yeniden yapılmış gibi sunulamaz. Bu işlem eğitim kümesini değiştirmedi ve model eğitmedi.

## Beyan edilmiş üst kaynak ilişkileri

v4 envanterindeki açık `kurum/depo` biçimli kaynak beyanları yönlü bir grafik olarak çıkarıldı. 3.232 kayıtta 175 böyle bağlantı bulundu; 409 genel veya bu biçimde olmayan beyan bu grafiğe alınamadı. Envanterden birden çok kaydı birleştiren 46 bağlantılı grup, toplam 120 kayıt içeriyor. Bunlar yalnızca **olası kaynak ilişkileridir**: aynı grubun üyeleri aynı metni içeriyor veya aynı haklara sahip demek değildir. Kaynak beyanı eksik olan kümelerin bağımsız olduğu da söylenemez. [Toplu rapor](reports/source-lineage-directed-20261206.json) ham metin ve kaynak kimliği içermez; ayrıntılar yerelde kalır.

Bağlantının yönü önemlidir: bir karma veri kümesi hem Wikipedia'yı hem bir değerlendirme kümesini kaynak olarak gösterebilir; bu durum Wikipedia'nın değerlendirme kümesinden türediği anlamına gelmez. Yalnızca kendi **yönlü üst kaynak zincirinde** olası benchmark sinyali bulunan yedi aday, otomatik olarak ek incelemeye alındı. Böylece v5 envanteri 1.211 aday, 517 inceleme ve 1.504 bekletilen kayıttan oluşuyor; [değişim özeti](reports/source-lineage-review-20261206.json). Bu yedi kayıt için gerçek sızıntı kanıtlanmadı, geri kalanların da sızıntısız olduğu doğrulanmadı. v3 önizlemeleri v5 envanterine yeniden yapılmış gibi bağlanmamalıdır.

Önceki önizleme ve tokenizer pilotları bu güncellemeden önce oluşturuldu; bu işlem eğitim kümesini geriye dönük değiştirmez. Nihai veri seçimi için kaynak ve değerlendirme verilerini belge düzeyinde karşılaştırmak, üst kaynak koşullarını ve eksik beyanları ayrıca incelemek gerekir.

## Türkçe sözcük biçimleri içeren kaynak incelemesi

[Turkish Sentences](https://huggingface.co/datasets/NumanKaanKaratas/turkish-sentences) kartı Türkçe cümleler, kısa sözlük girdileri ve biçimbilim odaklı sözcükler ile MIT lisansı beyan ediyor. Kart ve `metadata.json` incelenen sürümde girdilerin özgün kaynaklarını veya üretim yöntemini açıklamıyor; beyan edilen lisans içeriğin tüm haklarını bağımsız olarak doğrulamaz. Doğal insan metni, sentetik metin veya ikisinin karışımı olduğu bu incelemede saptanmadı.

`64f01804b6dd6952fed6e19030bb63401397a742` depo sürümündeki 102.255.694 baytlık Parquet dosyası o tarihteki 20 GB sınırı ve 5 GB boş alan payı korunarak yerel karantinaya indirildi; boyutu ve sağlayıcının bildirdiği SHA-256 özeti doğrulandı. Eğitim havuzuna veya Git'e eklenmedi. Dosyada 1.978.236 satır var. Aralıklı her 989. satır alınarak 2.001 kayıt incelendi: 110'u 80 karakterden kısa, 2.000'i Türkçeye özgü karakterlerden en az birini içeriyor. Son sayı dil tespiti değildir. Dört sınırlı mahremiyet örüntüsünde veya örnek içi tam tekrar kontrolünde eşleşme bulunmadı; bu kişisel veri veya başka tekrar yok demek değildir.

Mevcut `corpus-20261206T192736Z` eğitim ve doğrulama pencereleriyle aynı normalize metin veya en az 0,7 Jaccard benzerliği olan karşılaştırılabilir beş-kelime dizisi bulunmadı. 110 kısa kayıt pencere oluşturmadı ve oluşturulan pencerelerden 347'si 10 farklı diziden kısa olduğu için yakın tekrar hesabına girmedi. Bu örneklem tüm dosyayı temsil etmez; test bölümü, harici benchmarklar, farklı ifadeli tekrarlar ve kaynak hakları denetlenmedi. Metin içermeyen [sayısal rapor](reports/turkish-sentences-review-20261206.json) sürüm ve dosya özetlerini kaydeder. Kaynak, köken ve haklar netleşene kadar eğitim ve yayın için onaylı değildir.

PyArrow kurulu bir ortamda kontrol, karantinadaki doğrulanmış dosya ve yerel korpusla tekrar çalıştırılabilir:

```sh
python audit_parquet_candidate.py data/quarantine-turkish-sentences-64f01804 data/corpus-20261206T192736Z --output data/turkish-sentences-review-yeni.json
```


## Tokenizer için biçimbilim benchmark adayları — 7 Aralık 2026

[Turkish Web Treebank](https://github.com/google-research-datasets/turkish-treebanks) deposu Apache-2.0 lisansı bildiriyor. `40838e5cbe3f2882d4e768a3d782e6219e50b52a` revizyonundan `web.conllu` (2.924.696 bayt; SHA-256 `d6f92b12b74f367a36e30dd3d644d7a0bb01a991584602e6e69f1191664f86bf`) ve `wiki.conllu` (4.442.922 bayt; SHA-256 `58f049fae8d0653ba0940a58168c17c7cebbc50f88cad2985d12d34ac1b9acde`) yerel `data/` altında tutuluyor, Git'e eklenmiyor. Resmî okuyucudaki sıra kuralını her dosyada ayrı uygulayan ön ölçüm, test bölümünü bilerek dışarıda bırakıyor; kod ve sayısal sonuç [raporda](reports/twt-morphology-20261207.json). Bu, morfolojik sınır uyumu metriğidir; LLM kalitesi veya tokenizer seçimi sonucu değildir.

[UD Turkish BOUN](https://universaldependencies.org/treebanks/tr_boun/index.html) 9.761 elle etiketli cümle içeriyor; lisansı CC BY-SA 4.0 ve biçimbilim özellikleri, lemma ve etiketler elle düzeltilmiş. [SIGMORPHON 2024](https://github.com/sigmorphon/2024InflectionST) Türkçe çekimi için 380 lemma ve ortalama 211,2 biçimlik paradigma bildiriyor; lisansı ayrıca doğrulanmalı. Bunlar ek değerlendirme adaylarıdır, eğitim verisi değildir; yeniden dağıtım koşulları ve benchmark sızıntısı ayrıca incelenmeli.

## Türkçe LLM değerlendirme adayları — 7 Aralık 2026

[TurkBench](https://arxiv.org/abs/2601.07020) makalesi 8.151 örnek ve 21 alt görevle altı Türkçe değerlendirme kategorisi bildiriyor; EACL 2026 SIGTURK kabulünü belirtiyor. [Cetvel](https://arxiv.org/abs/2508.16431) çalışması 23 görevi yedi kategoride topluyor; [resmî uygulama](https://github.com/KUIS-AI/Cetvel) çeşitli soru-cevap, çoktan seçmeli, çıkarım, sınıflandırma, çeviri, özetleme ve dil düzeltme görevlerini listeliyor. Bunlar genel Türkçe model kıyasına adaydır; Umay'ın belge/muhasebe kullanımını doğrudan ölçmez. İçerikleri alınmadı. Her görev için bileşen veri lisansı, sürüm, split, puanlama ve eğitim korpusuyla örtüşme ayrı denetlenmeli; değerlendirme örnekleri eğitimden ve prompt kütüphanesinden uzak tutulmalıdır.

## 7 Aralık 2026 — daha büyük CPT korpus adayları

**TurkishFineWeb2-Cleaned** en güçlü ölçek adayı olarak öne çıktı: kartta 63.260.614 satır, 70.466.784.085 bayt ve yaklaşık 37,76 milyar tokenizer tokenı bildiriliyor; lisans alanı ODC-By. Kart, `metadata.url`, tarih, dil güveni, yinelenen küme boyutu ve fastText kalite skoru alanlarını; ek kalite ve yakın tekrar filtrelerini açıklıyor. Bunlar yayımlayanın beyanlarıdır. Yerel makinenin boş diski tam kümenin altındadır; kullanıcı sunucusundaki karantina alanına başlatılan indirme 2026-12-06 22:01:44 UTC'de canlı doğrulandı: 18.823.645.848 bayt vardı, dosya sisteminde 378.555.932.672 bayt boştu. Komutta hız sınırı yoktu; 21:43:18 UTC'de alınan log örnekleri yaklaşık 8,57–12,2 MB/s gösteriyordu. 203 Parquet parçasını sırayla işleyip yalnızca seçilmiş/filtrelenmiş çıktıyı tutmak uygun araştırma yoludur. Dataset Viewer tek satır isteğini bile 422 ile reddetti: bir row group okumaya 1.143.286.318 bayt gerekmiş, 300.000.000 bayt sınırı aşılmış. Daha sonra iki ayrı Parquet parçasından sabit tohumlu 800 satır örneklendi: dil ve kalite skorlarının medyanı yaklaşık 1,0 olsa da sınırlı taramada 11 e-posta ve 2 cep telefonu biçimi sinyali bulundu; mevcut pilotla birebir eşleşme yoktu. Bunlar doğrulanmış kişisel veri değildir. [Örnekleme raporu](reports/fineweb2-shard-sample-20261207.json) ham metin içermez. Kaynak eğitim havuzuna eklenmedi. [Kaynak kartı](https://huggingface.co/datasets/moganai/turkishfineweb2-cleaned), sabit Hub revizyonu `7c5bd76fa456f1748ceb603d8e57acf24a173339`.

### Lisans sınırı

Veri kartı upstream FineWeb-2/Common Crawl içeriğini ODC-By ile dağıttığını beyan ediyor. [ODC-By 1.0 metni](https://opendatacommons.org/licenses/by/1-0/) ise lisansın veritabanı haklarını kapsadığını, tek tek içeriklerin bağımsız telif, veri koruma, gizlilik veya kişilik haklarına tabi olabileceğini ve bu hakların ayrıca incelenmesi gerekebileceğini söylüyor. Bu nedenle karttaki ODC-By etiketi tek başına her kaynak sayfasının metnini yeniden dağıtma veya model eğitiminde kullanma iznini kanıtlamaz. Tam otomatik audit yalnızca dosya bütünlüğü ve sınırlı içerik sinyalleri sağlayacak; hukuki hak/mahremiyet incelemesinin yerini tutmayacak.

**afkfatih/turkish-cpt-dataset** kartta 1.908.378 satır, yaklaşık 2,19 milyar token, %80 Türkçe / %20 İngilizce ve 3.635.810.801 bayt bildiriyor; birleşik veri için CC-BY-4.0 yazsa da bileşenlerin kendi lisanslarının geçerli kaldığını söylüyor. Aralıklı 1.200 satırlık örnekte 17 e-posta ve 5 Türkçe cep telefonu biçimi sinyali bulundu; örneğin mevcut pilot korpusla normalize birebir eşleşmesi yoktu. Bu sınırlı desen eşleşmeleri gerçek kişisel bilgi kanıtı değildir, ancak filtreleme olmadan alınmaması gerektiğini gösterir. Tek `text` alanı bulunması, karttaki upstream kaynakları satır düzeyinde ayırmayı mümkün kılmıyor. [Kaynak kartı](https://huggingface.co/datasets/afkfatih/turkish-cpt-dataset).

**Ethosoft/Turkish_corpus** kartta 6,65 milyon satır / 9.310.333.786 bayt ve MIT derleme lisansı bildiriyor; aynı kart üst kaynak şartlarının ayrıca incelenmesini istiyor. Metaveri şeması `source_dataset/config/split/field` sağlıyor. Viewer'dan yalnızca 400 satır örneklenebildi; sekiz aralıklı istekte 422 döndü ve başarılı örneklerin hepsi `ytu-ce-cosmos/Cosmos-Turkish-Corpus-v1.0` kaynağındandı. Bu örneklerin altısında e-posta biçimi eşleşti. Bu, temsilî veya eğitim için temiz bir örnek değildir. [Kaynak kartı](https://huggingface.co/datasets/Ethosoft/Turkish_corpus).

Örnekler yalnızca otomatik ön taramadır; ham metin rapora yazılmadı. Üç adayın hiçbiri şu aşamada eğitim için onaylanmadı. Sayısal örnekleme, kaynak lisansları/hakları, kapsamlı mahremiyet, içerik kalitesi veya benchmark sızıntısı incelemesinin yerini almaz. Ayrıntılar: [ham metin içermeyen örnekleme raporu](reports/source-candidate-review-20261207.json).

### ODC-By etiketi ile web sayfası içeriğinin ayrımı

TurkishFineWeb2 kartı FineWeb-2/Common Crawl üst verisini ODC-By olarak tanımlar. Ancak [ODC-By lisansı](https://opendatacommons.org/licenses/by/1-0/) 2.4. maddede veri tabanı lisansının içerikteki bağımsız eserlerin telif, mahremiyet veya kişilik haklarını kapsamadığını; [Common Crawl kullanım şartları](https://commoncrawl.org/terms-of-use) ise taranan içeriğin kaynak site koşullarına tabi olabileceğini ve hak sahiplerinin sorumluluğunu açıkça belirtir. Bu belgelerden çıkan pratik sonuç: derleme lisansı tek başına her sayfa metninin yeniden kullanım hakkını kanıtlamaz. Bu bir hukuki görüş değildir; URL/alan adı bazında kaynak ve hak incelemesi yapılana kadar FineWeb2 karantinada kalır ve model eğitimine alınmaz.

### Karantina indirimi sonrası denetim

23:20:43 UTC'de Wget PID 3419206 artık çalışmıyordu; sabit manifestteki 203 parçanın tamamı tam boyuttaydı ve toplam 70.466.784.085 baytla birebir eşleşti. Bu dosya boyutu kontrolü SHA-256 veya Parquet içeriği doğrulaması değildir.

Denetim için ayrı bir PyArrow 24.0.0 sanal ortamı hazırlandı. İlk tam tarama denemesi, uzun ve e-posta biçimi taşımayan metinlerde Python regex'inin aşırı geriye dönüşüne takıldı; rapor yazılmadan durduruldu. `corpus.privacy_flags` e-posta kontrolü aynı eşleşmeleri doğrusal biçimde arayacak şekilde düzeltildi; testler ve kısa metinlerde eski örüntüyle eşleşme paritesi doğrulandı. Düzeltilmiş kodla tam tarama yeniden başlatıldı. 7 Aralık 07:08:17 UTC kontrolünde uzaktaki işlem canlıydı ve `0192.parquet` parçasını okuyordu (203 shard içinden, 0 tabanlı sıra); JSON raporu henüz yazılmamıştı. 203 Parquet dosyasının toplamı 70.466.784.085 bayt ve manifestteki beklenen değerle birebir eşleşiyor; dizindeki daha büyük `du` ölçümüne indirme logları da dahil. Araç her shard'ı kaynak manifestteki SHA-256 ile karşılaştırır ve ham metni rapora yazmaz. Eksik/bozuk shard, kaynak hash uyuşmazlığı veya manifest hatasında `incomplete` üretip çıkış kodu 2 verir. SHA alma ve Parquet taraması veriyi iki kez diskten okuduğundan indirme bitmeden başlatılmamalı. Tarama henüz tamamlanmadı; süre tahmini yok.

```sh
python audit_fineweb2.py /home/architect/mistizik-data/quarantine/turkishfineweb2-cleaned --output /home/architect/mistizik-data/quarantine/turkishfineweb2-cleaned/audit-20261206T2339Z.json
```

`pin_fineweb2_hashes.py` Hub LFS SHA-256 değerlerini sabit ana veri revizyonundan alır ve Parquet dönüştürme dalının 203 shard'ının bunlarla eşleştiğini doğrular; Hugging Face [Parquet dönüşüm düzenini](https://huggingface.co/docs/dataset-viewer/parquet) açıklar. Uyuşmazlıkta manifesti değiştirmez. 7 Aralık canlı API kontrolünde 203/203 dosyanın boyut ve SHA-256 değerleri eşleşti; ana revizyon `7c5bd76fa456f1748ceb603d8e57acf24a173339`, dönüştürme commit'i `51e5b11dce7fe8fd7a8da239908888f2134cbbfc` idi. Kaynak hash'leri uzak indirme manifestine atomik olarak yazıldı. Sonraki tam tarama 203/203 dosyanın boyutunu, kaynak SHA-256 değerini, Parquet footer/şemasını ve metin sütunlarını doğruladı ([tam rapor](reports/fineweb2-full-audit-20261207.json)). `integrity_complete` yalnızca dosya bütünlüğü ve yapısal tarama anlamına gelir; lisans, mahremiyet, kalite veya eğitim onayı değildir.

### 7 Aralık ek Türkçe aday kartları taraması

Üç ilave Hugging Face kartı yayıncı metaverisi ve lisans beyanı bakımından tarandı. [Mogan Turkish Web](https://huggingface.co/datasets/moganai/mogan-turkish-web) yaklaşık 32,46 milyon belge/23 milyar token bildiriyor; URL ve `had_pii_masked` alanları ile PII maskeleme iddiası yararlı köken sinyalleri, ancak ODC-BY/Common Crawl kaynak hakları çözülmüş değil. 12 eşit aralıklı 50-satırlık Viewer isteğinin yalnızca altısı başarılı oldu; erişilen 300 örnekte dil skoru medyanı 0,990, 4 kayıt `had_pii_masked=true` idi, bir kayıtta sınırlı Türkiye cep telefonu örüntüsü eşleşti. Bu sinyal doğrulanmış kişisel bilgi sayısı değildir; ayrıca yarım örnek penceresi eksik kaldı. [Turkish Instruction Dataset](https://huggingface.co/datasets/tascib/turkish-instruction) 324.080 SFT satırı bildiriyor; 225.867 satır OpenHermes türevi ve kart bu parçanın lisansını açıkça belirtmiyor. [Turkish Pretraining Corpus](https://huggingface.co/datasets/tascib/turkish-llm-dataset) kendi derlemesine CC BY-SA 4.0 yazsa da FineWeb-2 ve diğer üst kaynakların koşullarının yürürlükte kaldığını söylüyor; 511 GB olduğu için 400 GB ev sunucusuna sığmaz. Hiçbiri eğitim onayı almadı. [Sayısal kart triage raporu](reports/tr-candidate-cards-20261207.json) ve [ham metin içermeyen Mogan örnekleme raporu](reports/mogan-turkish-web-sample-20261207.json).

[Turkish Knowledge SFT](https://huggingface.co/datasets/Uunan/turkish-knowledge-sft) kartı 300.366 sentetik Türkçe bilgi/SFT satırı ve Apache-2.0 lisansı beyan ediyor; kartta üretici model adı belirtilmiyor. Sabit Hub revizyonunda 12 eşit aralıklı pencereden 300 satır tarandı: 295 dolu kullanıcı/asistan çifti vardı; 5 satırda alanlardan biri boştu. Örnek içi tam çift tekrarı ve mevcut pilotla birebir eşleşme görülmedi; basit iletişim bilgisi örüntü taraması eşleşme bulmadı. 295 örneğin tümünde `thinking` alanı doluydu; bu alan eğitim hedefi yapılmamalı. Bu 300 satırlık tarama doğruluk, çeşitlilik, gizlilik, harici benchmark sızıntısı veya sentetik cevap kalitesini doğrulamaz; eğitim onayı değildir. Sayılar [ham metni içermeyen örnekleme raporunda](reports/turkish-knowledge-sft-sample-20261207.json).

[Turkish Number Words 1M](https://huggingface.co/datasets/GoktugD/turkish-number-words-1m) kartta CC0-1.0 olarak sunulan, deterministik sentetik bir alt görev verisidir; sayıdan Türkçe yazımına dönüşümü incelendi. Sabit Hub revizyonu `fdec892eebeb53dfed389018f46c0b12b1d270f9` altındaki 10.000 validation satırının tamamı, veri üreticisinin kodundan bağımsız uygulanan Türkçe bir sayı-yazım kuralıyla eşleşti; dosya SHA-256 ve satır parmak izi özeti [raporda](reports/turkish-number-words-validation-audit-20261207.json). Bu, dar beceri için güçlü doğruluk sinyali ama doğal diyalog, para/kuruş, ondalık, bağlam içi ekler veya genel Türkçe yeterlilik kanıtı değil. Validation bölümü bu denetimde kullanıldığı için artık bağımsız Umay değerlendirmesi olarak kullanılmamalı; upstream test bölümü açılmadı. Yalnızca ayrı bir sayı-yazımı görevi için, train split'i aynı doğrulamalardan geçirilip eğitim örnekleri SFT şablonuna dönüştürülürse aday olabilir; genel ön eğitim korpusuna eşdeğer değildir.

7 Aralık'taki ilk devam kontrolünde bu ortamın SSH anahtarı reddedildi. Ardından kullanıcı tarafından sağlanmış SSH parolasıyla salt okunur erişim sağlandı ve indirme süreci aşağıdaki güncel anlık görüntüde doğrulandı.

7 Aralık 07:21:03 UTC'deki boyut denetiminde sabit manifestteki 203/203 Parquet shard'ı mevcuttu ve her birinin boyutu manifestle eşleşiyordu (70.466.784.085 bayt). Dizin toplamı 70.573.032.588 bayttı; buna Parquet dışındaki indirme günlükleri ve hazırlık dosyaları dahildir. Tam hash/Parquet denetimi 07:19:28 UTC'de hâlâ çalışıyor, `0197.parquet` dosyasını okuyordu ve rapor yazmamıştı. Anlık ölçüm [ilerleme raporunda](reports/fineweb2-audit-progress-20261207.json); bu, tam denetimin sonucu değildir.

7 Aralık 07:31 UTC'de tam tarama sonlandı ve [tam rapor](reports/fineweb2-full-audit-20261207.json) `integrity_complete` verdi: 203/203 shard, 70.466.784.085 bayt, 63.260.614 satır; manifest hatası, eksik shard, hash uyuşmazlığı, şema hatası veya boş metin satırı yok. Denetim ham metni saklamadı. Satırların 63.217.284'ünde (%99,93) Türkçeye özgü harf var; bu dil tanıma testi değildir. Yayıncıdaki MinHash küme metaverisine göre 41.034.268 satır (%64,87) küme boyutu 1'den büyük. FastText temizleme skoru 0,9 altındaki 3.346.887 satır, kaynağın kendi skorundan türetilen bir eleme sinyalidir. Sınırlı örüntü taraması 626.332 e-posta, 278.181 Türk cep telefonu, 834 etiketli kimlik ve 1.247 etiketli vergi numarası satır sinyali buldu; desen grupları örtüşebilir ve bunlar doğrulanmış kişi/vergi kaydı sayısı değildir. Bu yoğun sinyaller nedeniyle ham veri eğitim için onaylanmadı. Web sayfası hakları, kapsamlı mahremiyet, gerçek dil/kalite, tekrarların satır düzeyinde incelenmesi ve benchmark sızıntısı hâlâ açık.

### Uzak indirme ilerlemesi — 7 Aralık devam kontrolü

`architect@192.168.1.23` üzerinde salt okunur SSH kontrolüyle `wget` PID 3419206 canlı doğrulandı. 2026-12-06 22:27:08 UTC anında 203 parçanın 99'u beklenen tam boyuttaydı (36.144.393.887 bayt), `0099.parquet` kısmi, 103 parça henüz yoktu; toplam klasör 36.335.734.868 bayt, dosya sistemi boşluğu 361.042.677.760 bayttı. Wget geçen 51 dakikayı ve son parçalarda 10,4–10,9 MB/s hızları raporladı; komutta hız sınırı yok. Bu yalnızca o anın görüntüsüdür.

Uzak manifestin gerçek revizyon alanı `hub_revision_before`, toplam boyut alanı `expected_total_bytes`; denetim aracı ikisini de doğrulayacak şekilde eşlendi. Uzak makinede PyArrow yoktu; veri indirilirken paket kurulmadı. Denetim için izolasyonlu PyArrow ortamı indirme bittikten sonra hazırlanmalı.

22:34:32 UTC'deki yeni salt okunur kontrolde Wget hâlâ canlıydı (58:34 çalışma süresi). Klasör 40.337.812.855 bayt, diskte 357.012.520.960 bayt boştu; logda `0110.parquet` tamamlanmış ve `0111.parquet` 47.294 baytta kısmi görünüyordu. Son dört tamamlanan parçada hız 10,2–10,9 MB/s aralığındaydı. Bu ölçüm anlık durumdur; tam dosya sayısı ve bütünlük, indirme tamamlandıktan sonraki manifest denetimiyle doğrulanacak.

22:37:35 UTC'deki devam kontrolünde PID 3419206 ile aynı sınırsız Wget süreci canlıydı. Klasörde 117 Parquet dosyası vardı; 22:37:02 UTC'de toplam klasör boyutu 42.026.976.648 bayt, dosya sistemi boşluğu 355.351.158.784 bayttı. `0116.parquet` 293.869.433 bayt olarak listelenen son parça, indirme sırayla devam ediyor. Yaklaşık 70,47 GB'lık sabit manifestin kalan kısmı indirilmedikçe denetim ve eğitim başlamayacak; dosya sayısı bu anlık görüntüde ayrıca manifest boyutlarına göre doğrulanmış tam-parça sayısı değildir.

22:40:28 UTC'de Wget PID 3419206 hâlâ canlıydı; karantina dizini 44.283.473.775 bayt, dosya sisteminde 353.094.029.312 bayt boş alan vardı. 123 Parquet dosyası bulunuyordu ve en son değişen dosya `0122.parquet` idi. Bu salt okunur ilerleme görüntüsü dosyaların tamlığını doğrulamaz; SHA/Parquet denetimi indirme tamamlanınca yapılacak.

22:46:59 UTC'deki son kontrolde PID 3419206 canlıydı; dizin 48.612.656.339 bayt, boş disk 348.764.680.192 bayt ve Parquet dosyası sayısı 135'ti. Son değişen parça `0134.parquet` idi. İndirme tamamlanma ve bütünlük durumu ayrıca doğrulanmadı.

22:51:54 UTC'de aynı Wget PID 3419206 canlıydı; dizin 51.794.761.099 bayta, Parquet sayısı 145'e ulaşmıştı. Dosya sisteminde 345.582.190.592 bayt boştu; son değişen parça `0144.parquet` idi. Bu ilerleme görüntüsü shard boyutlarını veya SHA değerlerini doğrulamaz.

23:00 UTC civarında Wget PID 3419206 hâlâ canlıydı; karantina klasörü 57.184.083.313 bayt, boş disk 340.192.518.144 bayt görünüyordu. Uzak manifest artık 203/203 kaynak SHA-256 değerini ve dönüştürme commit'ini içeriyor. İndirme hâlâ tamamlanmamıştı; bu kontrol dosyaların içeriğini doğrulamaz.

23:05:57 UTC'de aynı Wget süreci canlıydı. Karantina dizini 61.103.719.745 bayta, Parquet dosya sayısı 173'e ulaştı; diskte 336.272.023.552 bayt boştu. Son değişen dosya `0172.parquet` idi. Dosya sayısı kısmi dosyaları içerebilir; tamamlanma ve hash doğrulaması yapılmadı.

23:14:07 UTC salt okunur kontrolünde Wget PID 3419206 hâlâ canlıydı. Manifestteki 203 shard boyutuna göre 189 dosya tam, `0189.parquet` kısmi ve 13 dosya henüz yoktu; toplam indirilen bayt 66.268.488.086, kullanılabilir disk 331.007.205.376 bayttı. Bu hafif dosya boyutu kontrolü SHA-256 veya Parquet içeriğini doğrulamaz.
