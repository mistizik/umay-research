# Tokenizer başlangıç veri kümesi — 4 Aralık 2026

Bu rapor yerel veri hazırlama koşusunu özetler. Ham metinler ve sayfa önbelleği Git deposunda yayımlanmaz. Kaynak kartlarının beyanları bağımsız hukuki veya gizlilik denetimi değildir.

İndirilen ve birebir/yakın tekrar filtresini geçen **4.995** kayıttan **3.497** kayıt seçildi. Veri `train`, `validation` ve `test` dosyalarında UTF-8 JSONL olarak saklanır.

| Bölüm | Türkçe belge | İngilizce belge | Türkçe metin baytı | İngilizce metin baytı |
|---|---:|---:|---:|---:|
| train | 2.218 | 459 | 933.885 | 233.481 |
| validation | 346 | 70 | 142.522 | 35.608 |
| test | 336 | 68 | 138.585 | 34.579 |

Türkçe metin miktarı her bölümde yaklaşık %80’dir. İngilizce kaynak yalnızca Wikipedia’dır. Türkçe metinler Wikipedia, sentetik belgeler ve sentetik günlük diyaloglardan gelir. Denge bayt bazında yapılır; belge sayıları eşit değildir. Testteki 68 İngilizce belge geniş genelleme için yeterli kabul edilmemelidir.

## Kaynaklar

- [Wikimedia Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), `20231101.tr` ve `20231101.en`: gözlemlenen depo sürümü `b04c8d1ceb2f5cd4588862100d08de323dccfbaa`. Kart lisans etiketleri: CC BY-SA 3.0 / GFDL; kaynak şartları farklı olabilir.
- [MoganAI Turkish Synthetic Documents](https://huggingface.co/datasets/moganai/turkish-synthetic-documents), `default`: gözlemlenen depo sürümü `d1841c6012f63654f783f7f35ec7e5ee71ce57b8`. Kart lisans notu: CC BY 4.0.
- [Turkish Daily Dialogues 5K](https://huggingface.co/datasets/3nesdeniz/turkish-daily-dialogues-5k), `default`: gözlemlenen depo sürümü ve diğer ayrıntılar yerel `manifest.json` dosyasındadır. Kart lisans notu: CC BY 4.0.

Dataset Viewer belirli bir revizyona sabitlenemez; SHA, indirme öncesi/sonrası Hub depo durumunu gösterir. Bu değer içerik sürümünün kriptografik kanıtı değildir. Her çıktı dosyasının SHA-256 özeti yerel `manifest.json` içindedir. Diyalog kümesinin kendi train/validation/test ayrımı korunur; Wikipedia ve belge örnekleri belge kimliğiyle ayrılır. Normalize birebir ve belirli SimHash benzerleri ayıklanır; tüm yakın tekrarlar veya diğer benchmarklarla sızıntı denetlenmiş değildir.

Yalnızca kaynakların ilk sayfaları ve belge başına ilk 512 karakteri kullanıldı. Sentetik içerik gerçek gündelik Türkçeyi, hatalı yazımları ve gerçek muhasebe belgelerini temsil etmez. Bu küçük küme hattı çalıştırmak ve ön deney yapmak içindir; yayınlanabilir tokenizer karşılaştırması için daha çok, çeşitli ve hakları incelenmiş veri ile bağımsız değerlendirme gerekir. Önbellekte kaynakların ham metinleri bulunabilir; gizlilik filtresi yalnızca ansiklopedi metinlerinin seçilen bölümünde e-posta ve Türkiye cep telefonu biçimlerini tarar. Tüm kişisel verilerin temizlendiği iddia edilmez.

Kaynak hakları, satırların atıf koşulları ve özel Mistizik lisansıyla olası uyum, model veya veri yayımlanmadan önce ayrıca incelenmelidir.
