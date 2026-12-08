# Uzun bağlamlı model adayları — 2026-12-08

## Bulgular

Mistral-Nemo-Instruct-2407 mevcut 12B pilot tabanıdır. Sabit Hugging Face yapılandırması 40 katman, katman başına 8 KV başlığı, 128 boyutlu başlık ve 131.072 konum bildiriyor. BF16 KV önbelleği, tek dizi için yaklaşık `2 × 40 × 8 × 128 × 2 = 163.840` bayt/token eder: 128K'da yaklaşık 20 GiB, 256K'da 40 GiB. Model ağırlıkları, aktivasyonlar ve çalışma alanı bu hesaba dahil değildir. [Sabit Mistral yapılandırması](https://huggingface.co/mistralai/Mistral-Nemo-Instruct-2407/blob/main/config.json).

Qwen/Qwen3.5-9B karşılaştırmaya değer ikinci bir adaydır. Yayıncı kartı 9B parametre, yerel 262.144 token bağlam ve her 4 katmanda 3 Gated DeltaNet/linear-attention + 1 tam attention düzeni bildiriyor. 32 katmanın 8'i tam KV attention katmanı; tam attention KV başlık sayısı 4, başlık boyutu 256. BF16 KV için kaba üst sınır `2 × 8 × 4 × 256 × 2 = 32.768` bayt/token; 128K'da yaklaşık 4 GiB, 256K'da yaklaşık 8 GiB. Lineer attention durumunu, vision encoder'ı, model ağırlıklarını ve çalışma alanını bu hesaba katmadım; gerçek kullanımda ölçüm gerekir. [Qwen3.5-9B model kartı](https://huggingface.co/Qwen/Qwen3.5-9B) ve [Hugging Face Qwen3.5 mimari dokümanı](https://huggingface.co/docs/transformers/model_doc/qwen3_5).

Qwen3.5 kartı 201 dil/diyalekt desteği beyan ediyor ve metin-yalnız sunumda vision encoder'ı atlayarak KV için bellek bırakma seçeneği veriyor. Bu, Türkçe başarısının kanıtı değildir. Yayıncı, OOM durumunda bağlamı düşürmeyi öneriyor; ayrıca en az 128K'yı önerdiği senaryolar sunuyor. Bu bağlam değeri donanımda ücretsiz değildir. [Model kartı ve serving notları](https://huggingface.co/Qwen/Qwen3.5-9B).

Hugging Face Transformers, KV önbelleğini CPU'ya taşıma seçeneğini belgeliyor; bu VRAM kullanımını azaltır fakat veri hareketi nedeniyle üretimi yavaşlatabilir. Bu, Mistral Nemo'nun 8 GiB GPU'da 128K hızla çalışacağını göstermez. [KV cache offload dokümanı](https://huggingface.co/docs/transformers/en/kv_cache).

## Karar ve sonraki deney

Şimdilik 12B pilotu iptal etmeyelim; bu deney yalnızca 2K uzunlukta tamamlandı. İki ayrı pilot adapter ZIP'i yerel diskte ve özel Drive'da bütünlükleri doğrulanarak yedeklendi. Ancak nihai model tabanını yalnızca 12B beklentisiyle sabitlemeyelim. 8 GiB VRAM + en az 128K kullanım hedefi için Qwen3.5-9B, yeni ve ölçülmesi gereken bir adaydır; güçlü lineer attention oranı uzun bağlamın KV maliyetini azaltıyor, ama nicemlenmiş ağırlıklar + KV + çalışma alanının 8 GiB'ye sığacağı henüz gösterilmedi.

Yedek güvenceye alındıktan sonra aynı metin-yalnız prompt ve deterministik ayarlarla Mistral Nemo ile Qwen3.5-9B'de 8K/32K/64K/128K ön-doldurma, üretim ve bellek ölçümü yap. Sonra aynı Türkçe chat, belge çıkarımı ve talimat izleme setinde kör insan değerlendirmesi ekle. İlk deneyde batch=1, BF16 KV; ardından 4-bit ağırlık + BF16 KV, gerekiyorsa KV offload. 128K başarımı ve kalite ayrı ayrı raporlansın. Parametre sayısı, yayıncı bağlam limiti veya kayıp tek başına kalite kararı değildir.
