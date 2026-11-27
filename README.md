---
title: Türkçe Duygu Analizi
emoji: 🇹🇷
colorFrom: indigo
colorTo: pink
sdk: gradio
app_file: app.py
pinned: false
license: mit
---

# 🇹🇷 Türkçe Duygu Analizi (BERTurk)

E-ticaret ürün yorumlarını **olumlu / olumsuz** olarak sınıflandıran, [BERTurk](https://huggingface.co/dbmdz/bert-base-turkish-cased) modelinin ince ayarlanmış (fine-tuned) hâli. Hugging Face Spaces üzerinde Gradio ile canlı demo olarak çalışır.

**Teknolojiler:** PyTorch · Hugging Face Transformers & Datasets · scikit-learn · Gradio

## Veri seti

[`fthbrmnby/turkish_product_reviews`](https://huggingface.co/datasets/fthbrmnby/turkish_product_reviews) — yaklaşık 235 bin Türkçe e-ticaret ürün yorumu (`0` = olumsuz, `1` = olumlu).

- Hafif temizlik: HTML/URL silme, aşırı harf tekrarlarını kısaltma (`çoooook` → `çooook`), boşluk normalizasyonu
- Sınıf oranları korunarak **%80 eğitim / %10 doğrulama / %10 test** bölmesi

## Model ve eğitim

| Ayar | Değer |
|---|---|
| Temel model | `dbmdz/bert-base-turkish-cased` |
| Maks. token | 128 |
| Öğrenme oranı | 2e-5 (warmup %6, weight decay 0.01) |
| Epoch | 2 (erken durdurma, en iyi macro-F1 checkpoint'i seçilir) |
| Metrikler | Accuracy, Precision, Recall, Macro-F1 |

Veri seti dengesiz olduğundan (olumlu yorumlar ~%90) kayıp fonksiyonunda **sınıf ağırlıkları** kullanılır ve model seçimi accuracy yerine **macro-F1** ile yapılır.

## Kullanım

```bash
pip install -r requirements-train.txt

# Hızlı deneme (20K örnek)
python -m src.train --sample 20000 --epochs 1

# Tam eğitim (GPU önerilir — Colab T4'te ~1 saat) + Hugging Face Hub'a yükleme
huggingface-cli login
python -m src.train --push-to-hub <kullanici-adi>/berturk-duygu-analizi

# Komut satırından tahmin
python -m src.predict "Ürün harika, çok memnun kaldım" "Kargo rezaletti"

# Demo
python app.py
```

Test sonuçları eğitim sonunda ekrana basılır ve `models/berturk-duygu/test_metrics.json` dosyasına yazılır.

## Hugging Face Spaces'e yayınlama

1. Modeli eğitip Hub'a yükleyin (`--push-to-hub`).
2. Yeni bir **Gradio** Space oluşturun, bu repodaki `app.py`, `src/`, `requirements.txt` ve `README.md` dosyalarını yükleyin.
3. Space ayarlarında **Variables** kısmına `MODEL_ID = <kullanici-adi>/berturk-duygu-analizi` ekleyin.

## Proje yapısı

```
├── app.py               # Gradio demo (HF Spaces)
├── src/
│   ├── config.py        # Model, veri seti ve etiket ayarları
│   ├── preprocess.py    # Türkçe metin temizliği
│   ├── train.py         # İnce ayar + değerlendirme
│   └── predict.py       # Çıkarım
├── requirements.txt         # Demo bağımlılıkları
└── requirements-train.txt   # Eğitim bağımlılıkları
```
