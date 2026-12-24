# Yapay Zeka Modellerinin Doğruluk Puanını Tahmin Etme

Türkiye Yapay Zeka Akademisi, Makine Öğrenmesi Final Ödevi

**Hazırlayan:** Sudenaz Çetin

## Projenin amacı

Yeni bir yapay zeka modeli çıktığında ne kadar iyi olduğunu anlamak için onu birçok testten geçirmek gerekiyor. Bu projede şunu merak ettim: modelin boyutuna, türüne, mimarisine ve ne kadar yeni olduğuna bakarak alacağı puanı test etmeden tahmin edebilir miyim?

Tahmin ettiğim şey bir sayı olduğu için bu bir **regresyon** problemi.

## Veri seti

Hugging Face'in [Open LLM Leaderboard](https://huggingface.co/datasets/open-llm-leaderboard/contents) verisini kullandım. Her satır test edilmiş bir dil modeli. Toplam 4576 satır var, temizlikten sonra 4487 model kaldı.

Veriyi depoya koymadım, program doğrudan Hugging Face'ten okuyor.

| Kullandığım bilgi | Açıklama |
|---|---|
| `parametre` | Modelin boyutu (milyar parametre) |
| `tur` | Temel, ince ayar, sohbet veya birleştirme |
| `mimari` | Modelin yapısı: Llama, Qwen2, Mistral gibi |
| `hassasiyet` | Sayıların saklanma biçimi (float16, bfloat16) |
| `moe` | Birden çok uzman parçadan mı oluşuyor? |
| `sohbet_sablonu` | Test edilirken sohbet şablonu kullanılmış mı? |
| `resmi_saglayici` | Resmi bir firma mı yüklemiş? |
| `yukleme_tarihi` | Hugging Face'e yüklendiği tarih |
| **`puan`** | **Hedef değişken:** IFEval, BBH, MATH, GPQA, MUSR ve MMLU-PRO testlerinin ortalaması |

Puan doğrudan "yüzde kaç doğru yaptı" demek değil. Testler, rastgele cevap veren bir model 0 puan alacak şekilde ayarlanmış.

## Nasıl çalıştırılır?

```bash
pip install -r requirements.txt
python model_puani_tahmini.py
```

İnternet bağlantısı gerekiyor. Program bir dakikadan kısa sürüyor ve iki grafiği klasöre kaydediyor. Kütüphane sürümüne göre sonuçların virgülden sonrası biraz değişebilir.

## Neler yaptım?

1. **Tekrarlar:** İki kez test edilmiş 79 modelin birer kaydını sildim.
2. **Eksik değerler:** Veride eksik yok gibi görünüyordu ama `?`, boş yazı ve `-1` olarak girilmişler. Boyutu bilinmeyen 10 modeli sildim, mimarisi bilinmeyenleri "Diğer" yaptım, yükleme tarihi olmayanlara test tarihini yazdım.
3. **Aykırı değerler:** IQR yöntemine göre 362 model sınırı aşıyor. Bunlar hata değil, gerçekten büyük modeller. Bu yüzden silmedim, boyutun logaritmasını aldım.
4. **Yeni öznitelikler:** `log_parametre`, `model_yasi_ay` (model kaç aylık) ve `isimde_instruct` (adında instruct veya chat geçiyor mu).
5. **Encoding:** Tür, mimari ve hassasiyeti One-Hot Encoding ile sayıya çevirdim.
6. **Bölme ve ölçekleme:** Veriyi %60 train, %20 validation, %20 test olarak ayırdım. `StandardScaler`'ı sadece train verisinde eğittim.
7. **Öznitelik seçimi:** Lasso ile 17 öznitelikten 14'ünü seçtim.
8. **Modeller:** Linear Regression, Ridge, SVR ve Random Forest eğittim, 5 katlı çapraz doğrulama da yaptım.
9. **Hiperparametre ayarlama:** En iyi modeli Grid Search ile ayarladım.

6 testin ayrı ayrı puanları da veride vardı ama onları bilerek kullanmadım. Hedef zaten bunların ortalaması, kullansaydım modele cevabı söylemiş olurdum.

## Sonuçlar

Validation sonuçları:

| Model | MAE | RMSE | R² | Çapraz doğrulama R² |
|---|---|---|---|---|
| **Random Forest** | **3.520** | **5.341** | **0.754** | **0.712** |
| SVR | 3.893 | 6.176 | 0.671 | 0.590 |
| Ridge | 5.154 | 7.011 | 0.576 | 0.542 |
| Linear Regression | 5.154 | 7.011 | 0.576 | 0.542 |

Grid Search en iyi ayarları `max_depth=10`, `max_features=0.5`, `min_samples_leaf=1` olarak buldu. Validation RMSE 5.341'den 5.218'e düştü.

Ayarlanmış Random Forest'ın test sonuçları:

| MAE | MSE | RMSE | R² |
|---|---|---|---|
| 3.818 | 32.726 | 5.721 | 0.725 |

![Gerçek ve tahmin edilen puanlar](gercek_tahmin.png)

## Kısa yorum

**Hangi model daha iyi oldu?** Random Forest. Puanı ortalama 3.8 puan hatayla tahmin etti. Her modele ortalama puanı verseydim hata 8.9 puan olurdu. Bence Random Forest'ın önde olmasının nedeni, boyut ve puan arasındaki ilişkinin düz bir çizgi olmaması ve mimariye göre değişmesi. Doğrusal modeller bunu yakalayamıyor.

**Hangi öznitelikler önemli?** Açık ara en önemlisi modelin boyutu: büyük modeller genelde daha yüksek puan alıyor. Sonra modelin yaşı geliyor, eski modeller daha düşük puan alıyor. Üçüncü sırada Qwen2 mimarisi var.

![Öznitelik önemi](oznitelik_onemi.png)

**Sınırlılıklar neler?**

- Aynı kişinin yüklediği modeller birbirine benziyor. Modeli hiç görmediği kişilerin modellerinde deneyince hata 3.8 puandan 4.6 puana çıktı. Yani tamamen yeni modellerde bu kadar iyi olmayabilir.
- Gerçekte çok düşük puan alan bazı modellere yüksek puan verdi. Kötü eğitilmiş bir model, boyutuna ve türüne bakarak anlaşılamıyor.
- Veri Mart 2025'e kadar olan modelleri içeriyor, daha yeni modeller için güncellenmesi gerekir.
- Bu bir ilişki, kesin neden değil. Bir modeli sadece büyütmek puanını kesin artırır diyemem.
