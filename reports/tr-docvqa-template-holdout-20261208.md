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

Bu yalnızca **yeniden eğitim için aday bölmedir**; önceki 0.6B adaptörü aynı soru kalıplarını gördüğünden bu validation'da sınanamaz. Henüz bu yeni train bölmesiyle model eğitilmedi ve skor alınmadı. Kaynak sentetiktir; sonuç OCR, gerçek belge başarısı veya genel Türkçe yeterliliği göstermez. Kartın CC BY 4.0 beyanı korunmalı; atıf ve bildirim veriyle birlikte tutulur. Ham veri Git'e eklenmez.
