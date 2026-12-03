# Kredi Başvuru Değerlendirme: Temerrüt Riski Tahmini

Yapay Zekâya Giriş dersi dönem projesi (Zeynep ve Melih). Bir kredi başvurusunun 11 bilgisinden başvurunun **temerrüde düşme olasılığını** tahmin eden bir makine öğrenmesi modeli ve bu modeli kullanan **Streamlit** uygulaması.

## Ne yapar?

- Başvuru bilgilerini girince temerrüt riskini hesaplar ve **kredi çıkar / çıkmaz** kararını verir.
- Kararın nedenini gösterir: her bilginin riske katkısı (Shapley değerleri).
- Kredi çıkmayan başvurularda **"Kredi çıkması için ne değişmeli?"** önerisi sunar.
- Model başarısını (karşılaştırma, tahmin sonuçları, eşik analizi, öznitelik önemi) ve **maliyet simülasyonunu** gösterir.
- Veriyi tanıtır: veri seti özeti, demografik analiz, kredi amacına göre analiz.

## Uygulama sekmeleri

| Sekme | Alt sekmeler |
|---|---|
| Karar | Başvuru · Maliyet simülasyonu |
| Model sonuçları | Model karşılaştırması · Tahmin sonuçları · Öznitelik önemi · Eşik analizi |
| Veri | Veri seti · Demografik analiz · Kredi amacı |

## Yöntem

1. **Temizlik:** tekrar eden satırlar, 80 yaş üstü, 60 yılı aşan çalışma süresi ve 1 milyon doları aşan gelir çıkarıldı (32.581 → 32.399 satır).
2. **Bölme:** %80 eğitim (25.919) / %20 test (6.480), `stratify` ile. Eksik değer doldurma (medyan), one-hot kodlama ve ölçekleme `Pipeline` içinde yalnızca eğitim verisinden öğrenilir.
3. **Modeller:** Lojistik Regresyon, Karar Ağacı, Random Forest, Gradient Boosting. Aynı koşullarda 5 katlı çapraz doğrulama.
4. **Hiperparametre ayarı:** `GridSearchCV`, ölçüt F1.
5. **Açıklanabilirlik:** permutation importance (genel) ve Monte Carlo Shapley değerleri (tek başvuru, `yardimci.py`).

## Sonuçlar (test seti)

| Model | Doğruluk | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Lojistik Regresyon | 0,821 | 0,566 | 0,779 | 0,656 | 0,876 |
| Karar Ağacı | 0,918 | 0,874 | 0,731 | 0,796 | 0,907 |
| Random Forest | 0,932 | 0,925 | 0,751 | 0,829 | 0,936 |
| **Gradient Boosting** | **0,940** | **0,980** | 0,738 | **0,842** | **0,948** |

Hiperparametre ayarında eğitim ve doğrulama F1 farkı: Lojistik Regresyon 0,00 (eksik öğrenme), Karar Ağacı 0,02, Random Forest 0,19 (aşırı öğrenme), Gradient Boosting 0,02. Ayrıntılar `sonuc_hiperparametre.csv` dosyasında.

Seçilen model: Gradient Boosting (öğrenme hızı 0,05, 300 iterasyon, derinlik sınırsız). Varsayılan karar eşiği 0,50; eşik analizi ve maliyet simülasyonu uygulamada.

## Kurulum ve çalıştırma

Python 3.10 veya üstü gerekir.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Modeli yeniden eğitmek ve grafikleri üretmek için (isteğe bağlı):

```bash
python 01_eda.py
python 02_model.py
```

`kredi_modeli.joblib` bulunamazsa ya da sürüm uyumsuzsa uygulama modeli veriden yeniden eğitir.

## Dosyalar

| Dosya | Açıklama |
|---|---|
| `app.py` | Streamlit arayüzü (Karar, Model sonuçları, Veri sekmeleri) |
| `yardimci.py` | Model yükleme, tahmin ve Shapley açıklaması |
| `01_eda.py` | Keşifsel veri analizi ve grafikler |
| `02_model.py` | Temizlik, bölme, dört model, GridSearchCV, test sonuçları |
| `credit_risk_dataset.csv` | Veri seti |
| `kredi_modeli.joblib` | Eğitilmiş model |
| `sonuc_*.csv` | Model karşılaştırma, hiperparametre ve test sonuçları |
| `grafikler/` | EDA ve model grafikleri |
| `sunum/` | Sunum konuşma metni |

## Sınırlılıklar

Model geçmiş veriden öğrenir ve geçmişteki eşitsizlikleri tekrar edebilir. Ev durumu gibi dolaylı bilgilere yüksek ağırlık verir (kiracılarda temerrüt %31,6, ev sahiplerinde %7,5), bu yüzden dolaylı ayrımcılık riski taşır. Karar destek aracı olarak, insan denetimiyle kullanılmalıdır. Maliyet simülasyonundaki tutarlar örnek senaryodur, gerçek banka verisi değildir.
