# Mistizik — Umay ve İye araştırması

Umay 1.0 Türkçe ağırlıklı iki dilli ilk model hedefidir. Su İyesi (BPE), Ateş İyesi (Unigram) ve Yer İyesi (WordPiece) tokenizer adaylarının çalışma adlarıdır. Şu an veri envanteri ve deney taslağı vardır; model eğitilmiş veya makale yayımlanmış değildir. Ayrıntılar için ARASTIRMA.md dosyasına bakın.

## Uzun vadeli hedef

Mistizik; Türkçe belgeleri anlayan, masa başı ve muhasebe işlerinde insan denetimiyle çalışan kaynak kodu erişilebilir araçlar ve modeller geliştirmeyi hedefler. Belge verileri yerel kalır. Umay ilk model adayıdır; Fatrocu ile entegrasyon araştırılacaktır. Model henüz eğitilmemiştir ve sistem gerçek muhasebe işlemlerinde doğrulanmış değildir.

## Çalıştırma

```sh
python collect.py inventory
python collect.py pilot
python triage.py
python sample_sources.py
nix shell --impure --expr 'let p = (builtins.getFlake "nixpkgs").legacyPackages.${builtins.currentSystem}; in p.python3.withPackages (ps: [ ps.tokenizers ])' --command python benchmark.py
```

Envanter Hugging Face `language:tr` filtresini sayfalar; kartların doğruluğunu veya gerçek lisans uygunluğunu garanti etmez. Pilot Wikimedia Wikipedia'nın 20231101 Türkçe ve İngilizce train bölümlerinin ilk 500'er satırıdır. Satır numarası ve kaynak URL'si tutulur; Hugging Face dönüştürülmüş görüntüleyici verisinin kaynak sürümü sabitlenmemiştir. Ham veri ve üretilen tokenizerlar paylaşılmadan önce kaynak şartları ve kişisel veri gözden geçirilmelidir.

Deney aynı pilot ve 8000 sözlük sınırıyla byte-level BPE, WordPiece ve Unigram'ı karşılaştırır. Veri doküman kimliğine göre eğitim/teste ayrılır. Token/byte, bilinmeyen token ve metin geri dönüşü ölçülür; süreler yalnızca aynı makinedeki kaba ölçümlerdir. Gerçek sözlük boyutları ve dekoder davranışı farklı olabilir. Bilinmeyen tokenı veya geri dönüş hatası olan yöntemler güvenilir sayılmamalı.

Pilot rastgele veya çeşitli bir örneklem değildir, yakın tekrarlar ve kaynağın önceden görülmüş olması olasıdır; sonuçlar Türkçe başarısını veya model kalitesini ölçmez. Makale için farklı kaynaklardan temiz, lisansı incelenmiş dengeli veri; bağımsız test; model eğitimi ve eşit hesap bütçeli görev testleri gereklidir.

Veri eleme kapsamı ve ön kaynak incelemesi için [KAYNAKLAR.md](KAYNAKLAR.md) dosyasına bakın. Sınıflandırma lisans ya da kalite onayı değildir. `sample_sources.py` küçük, yerel inceleme örnekleri alır; genel indirme hattı veya 20 GB kota uygulaması değildir.

## Lisans

Projenin hak sahipleri tarafından bu lisansla sunulan içerikleri [Mistizik Community License 1.0](LICENSE) kapsamındadır. [Türkçe açıklama](LISANS-ACIKLAMA.md) lisansın yerine geçmez. Lisans OSI tarafından onaylanmamıştır; üçüncü taraf veri ve bağımlılıklar kendi şartlarına tabidir.
