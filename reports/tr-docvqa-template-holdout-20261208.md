# TR-DocVQA-Synth kalıp-ayrık SFT bölmesi — 8 Aralık 2026

`prepare_tr_docvqa_template_holdout.py`, önceki yapılandırılmış QA pilotundaki aynı soru kalıplarının train ve validation'da bulunması sorununa karşı ileriye dönük, ayrı bir veri bölmesi üretir. Sabit `Ethosoft/TR-DocVQA-Synth` revizyonunun SHA-256'ları doğrulanır; yalnız train ve kamusal validation annotation'ları yüklenir, upstream test split'i okunmaz.

Kalıp, denetim betiğiyle aynı biçimde tam `(question, field)` çiftidir. Seed 43, train annotation'larında tanımlanan 53 kalıptan 11'ini (yaklaşık %20) her belge türü temsili kalacak şekilde validation'a ayırdı. Train'de 1.500 belge ve 3.000 QA; validation'da 300 ayrı belge ve 600 QA var. Her iki bölüm contract/invoice/offer türleri arasında dengelidir. Üretilen örnekler arasında kalıp kesişimi 0, belge ID kesişimi 0'dır. Atılan alan değerleri kaynak kayda karşı doğrulanır.

Çalıştırma:

```sh
python -m unittest test_prepare_tr_docvqa_template_holdout.py test_prepare_tr_docvqa_sft.py
python prepare_tr_docvqa_template_holdout.py \
  --source-dir data/quarantine-tr-docvqa-synth-1f1ee4ba \
  --output data/quarantine-trdocvqa-template-holdout-20261208
```

Sonuç manifesti git-ignored `data/quarantine-trdocvqa-template-holdout-20261208/manifest.json` içindedir. `train.jsonl` SHA-256 `5e94d8611a2f7ad484c77388b276a61fc8d99ad1185e409f4f929bcbbbbedde6`; `eval.jsonl` SHA-256 `69d7ae1688d909d0cae9b4cf3249318534b993e81c59b88bb146ba3a12ad1bbf`. Dört odak test (yeni seçim/bölme testleri ve var olan hazırlayıcı testleri) geçti.

Bu yeni bölmeyle 8 Aralık'ta ayrı bir 12B QLoRA pilotu çalıştırıldı. Sabit temel model `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` (`a8e82a934394c6858f5ee545fa55e1e8cc67065f`) ve eğitim kaynağı `Ethosoft/TR-DocVQA-Synth` (`1f1ee4ba172c85a461fcbb62d41ddb04831f9736`) idi. 2.048 token uzunluğunda 375 optimizer adımı ve gradient accumulation 8 tamamlandı; ortalama eğitim loss'u `0.0162088263` oldu. 128 örnek/1.780 hedef assistant token üzerindeki aynı kaynak masked cross-entropy, temel modelde `0.2216624652`, adaptör sonrasında `0.0037311258` ölçüldü. L4'te toplam süre 7.839,6 saniye, tepe allocated/reserved VRAM 20,758/21,785 GiB idi. Bu çok düşük aynı-kaynak skoru ezberlemeyi yansıtabilir; genel kalite ya da insan değerlendirmesi değildir.

Adaptör ZIP'i Colab oturumunda `/content/umay-docvqa-12b-pilot-20261208/umay-12b-qlora-adapter.zip` konumunda, 11.938.871 byte ve SHA-256 `af7b30615a4135a1ddfd2bc00e9fdd1ff108393f9ed887ccfbd1b616629e9008` olarak doğrulandı. Sonrasında yerel ve özel Drive yedekleri alındı; Drive'dan geri indirilen dosyanın byte sayısı ve SHA-256'sı eşleşti, ZIP bütünlüğü geçti. Ayrıntılar ve bağlantı [pilot devir raporunda](umay-12b-qlora-pilot-handoff-20261208.md).

Bu yalnızca sentetik, JSON biçiminde yapılandırılmış fatura/sözleşme/teklif QA adaptörüdür; OCR, sayfa düzeni, gerçek belge, 128k bağlam, 8 GiB çıkarım veya genel sohbet ölçülmedi. Sıfır kalıp ve belge kimliği kesişimi aynı kaynaktaki yüzeysel sızıntıyı azaltır ama tek başına benchmark bağımsızlığı/genelleme kanıtlamaz. 12B adaptör temel modelden ayrı ağırlık gerektirir ve upstream lisans/notices hükümlerine tabidir; Umay 1.0 veya yayımlanmaya hazır bir model değildir. Kartın CC BY 4.0 bildirimi ve atfı korunmalı. Ham veri Git'e eklenmez.
