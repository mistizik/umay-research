# Ön inceleme sonuçları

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
