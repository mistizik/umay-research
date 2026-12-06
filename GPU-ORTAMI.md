# GPU ortamı ve eğitim deneyi

## Doğrulanan ortam

- Ubuntu WSL2; NVIDIA GeForce RTX 4060, 8.188 MiB toplam VRAM.
- Python 3.14.4; PyTorch 2.11.0+cu128; CUDA çalışma zamanı 12.8.
- `gpu_smoke.py` ile CUDA üzerinde küçük bir ileri yayılım, kayıp, geri yayılım ve optimizasyon adımı çalıştı; kayıp sonluydu ve ağırlık değişti. PyTorch tarafından ayrılan en yüksek bellek 18.319.360 bayttı; bu rakam dil modeli eğitimine ait değildir.
- BF16 desteği PyTorch tarafından `true` olarak bildirildi.
- Transformers 5.26.0, PEFT 0.22.0, Accelerate 1.16.0 ve bitsandbytes 0.50.2 ile aşağıdaki 4-bit LoRA deneyi çalıştırıldı.

Uzak ortam `$HOME/mistizik/ml-env` altında; PyTorch ve tokenizer bağımlılıkları proje altındaki ayrı dizinlere `.pth` ile bağlanmıştır. Sürücü WSL üzerinden sağlandığı için Linux içinde ayrı NVIDIA sürücüsü kurulmadı. Yalnızca `nvidia-smi` görülmesi PyTorch eğitimini doğrulamaz; gerçek GPU işlemi de denenmiştir.

## 4-bit LoRA ortam testi

6 Aralık 2026'da `qlora_smoke.py`, Apache-2.0 lisanslı `Qwen/Qwen2.5-0.5B-Instruct` modelinin `7ae557604adf67be50417f59c2c2f167def9a775` sürümünde iki kısa, tarafımızdan yazılmış Türkçe metinle çalıştırıldı. NF4 4-bit temel model ve BF16 hesaplama kullanıldı; q/v katmanlarında rank 4 LoRA ile 270.336 parametre eğitilebilir durumdaydı. İki adımda kayıp sonluydu, adaptör ağırlıkları değişti ve safetensors dosyasındaki 96 tensör sonlu olarak doğrulandı. Adaptör ayrı bir işlemde yeniden yüklenip sonlu çıktı üretti. [Ham ölçüm raporu](reports/qlora-smoke-20261206.json) PyTorch'un ölçtüğü tepe ayrılmış belleği 1.019.067.392 bayt, tepe rezervasyonunu 1.052.770.304 bayt olarak kaydediyor. Bu rakamlar tüm GPU kullanımını göstermez ve uzun metin veya daha büyük model için geçerli değildir.

Tekrar çalıştırmak için yukarıdaki paketlerin bulunduğu CUDA ortamında, **henüz bulunmayan** bir çıktı dizini seçin:

```sh
~/mistizik/ml-env/bin/python qlora_smoke.py --output ~/mistizik/qlora-smoke-YENI
```

İlk çalıştırma model dosyalarını Hugging Face'ten indirir. Çıktı yerel adaptör ve ölçüm raporudur; kendi tokenizer'ını kullanan hazır model üzerindeki bir kurulum testidir. Umay 1.0 eğitimi, Su İyesi testi veya model kalitesi değerlendirmesi değildir. Yeni tokenizer mevcut modelin içine doğrudan takılamaz; embedding uyarlaması ve ek eğitim gerektirir.

Umay'ın gerçek eğitim yönü için, tokenizer karşılaştırmasının daha büyük ve bağımsız verilerle tekrarı, veri kaynaklarının lisans/mahremiyet değerlendirmesi, temel model veya sıfırdan eğitim kararının kaynak maliyetleriyle ölçülmesi gerekir. 8 GB VRAM'e sığma tek başına kabul edilebilir hız veya doğruluk göstermez.
