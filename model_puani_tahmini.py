"""
Makine Öğrenmesi Final Ödev: Yapay Zeka Modellerinin Doğruluk Puanını Tahmin Etme

Amaç:
    - Bir dil modelinin (yapay zeka modelinin) testlerde kaç puan alacağını, model test edilmeden tahmin etmek
    - Bunun için modelin boyutu, türü, mimarisi ve yüklenme tarihi gibi bilgilerini kullandım

Problem türü:
    - Regresyon, çünkü tahmin ettiğim şey bir sınıf değil, sayı (puan)

Veri seti:
    - Hugging Face Open LLM Leaderboard: https://huggingface.co/datasets/open-llm-leaderboard/contents
    - Her satır test edilmiş bir yapay zeka modeli
    - Hedef değişken: 6 farklı testin ortalama puanı

Kullanılan kütüphaneler:
    - pandas, numpy, pyarrow: veriyi okuma ve düzenleme
    - scikit-learn: modeller, ölçekleme, çapraz doğrulama ve metrikler
    - matplotlib: grafikler

Çalıştırma adımları:
    1. pip install -r requirements.txt
    2. python model_puani_tahmini.py
    (Veri internetten okunduğu için internet bağlantısı gerekiyor.)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # grafikleri ekranda açmak yerine dosyaya kaydediyorum
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

KLASOR = Path(__file__).parent
# Veri ileride güncellenirse sonuçlarım değişmesin diye belirli bir sürümün adresini kullandım
VERI_ADRESI = (
    "https://huggingface.co/datasets/open-llm-leaderboard/contents/resolve/"
    "9c09a7cae43334062a82cb164f2ef255013dafa2/data/train-00000-of-00001.parquet"
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)


def metrikleri_hesapla(y_gercek, y_tahmin):
    mse = mean_squared_error(y_gercek, y_tahmin)
    return {
        "MAE": mean_absolute_error(y_gercek, y_tahmin),
        "MSE": mse,
        "RMSE": mse ** 0.5,
        "R2": r2_score(y_gercek, y_tahmin),
    }


# 1. Veriyi okuma
# 6 testin ayrı puanlarını almadım: hedef zaten bunların ortalaması, modele verseydim cevabı söylemiş olurdum
sutunlar = {
    "fullname": "model_adi",
    "Type": "tur",
    "Architecture": "mimari",
    "Precision": "hassasiyet",
    "#Params (B)": "parametre",  # milyar
    "MoE": "moe",
    "Chat Template": "sohbet_sablonu",
    "Official Providers": "resmi_saglayici",
    "Upload To Hub Date": "yukleme_tarihi",
    "Submission Date": "test_tarihi",
    "Average ⬆️": "puan",
}
df = pd.read_parquet(VERI_ADRESI)[list(sutunlar)].rename(columns=sutunlar)

# Tür isimleri uzun olduğu için kısalttım
tur_isimleri = {
    "fine-tuned": "ince_ayar",       # hazır bir modelin yeni veriyle eğitilmiş hali
    "merges": "birlestirme",         # birkaç modelin birleştirilmiş hali
    "chat models": "sohbet",
    "pretrained": "temel",           # sıfırdan eğitilmiş model
}
df["tur"] = df["tur"].apply(lambda t: next((kisa for uzun, kisa in tur_isimleri.items() if uzun in t), "diger"))

# 2. Veriye ilk bakış
print("--- VERİ İNCELEME ---")
print(df.head())
print(f"\nSatır sayısı: {df.shape[0]}, sütun sayısı: {df.shape[1]}")
print("\nVeri tipleri:")
print(df.dtypes)
print("\nTemel istatistikler:")
print(df[["parametre", "puan"]].describe().round(2))

# 3. Tekrar eden kayıtlar: bazı modeller iki kez test edilmiş, birini bıraktım
# İkisi de kalsaydı aynı model hem train hem test verisine düşebilirdi
onceki = len(df)
df = df.drop_duplicates(subset="model_adi").reset_index(drop=True)
print(f"\nTekrar eden {onceki - len(df)} kayıt silindi, {len(df)} model kaldı")

# 4. Eksik değerler: ilk bakışta eksik yok gibi ama "?", boş yazı ve -1 olarak girilmişler
print("\n--- EKSİK DEĞERLER ---")
print(f"İlk bakışta eksik değer: {df.isnull().sum().sum()}")
df["mimari"] = df["mimari"].replace(["?", "", "Unknown"], np.nan)
df["yukleme_tarihi"] = pd.to_datetime(df["yukleme_tarihi"].replace("", np.nan), errors="coerce")
df["test_tarihi"] = pd.to_datetime(df["test_tarihi"])
df.loc[df["parametre"] <= 0, "parametre"] = np.nan
print("Gizli eksikleri ortaya çıkarınca:")
print(df.isnull().sum()[lambda s: s > 0])

df = df.dropna(subset=["parametre"]).reset_index(drop=True)              # boyut çok önemli, tahmin etmek yerine sildim
df["mimari"] = df["mimari"].fillna("Diger")
df["yukleme_tarihi"] = df["yukleme_tarihi"].fillna(df["test_tarihi"])    # yükleme tarihi yoksa en yakın bilgi test tarihi
son_tarih = df["test_tarihi"].max()
df = df.drop(columns=["test_tarihi"])                                    # işi bitti, modele vermeyeceğim
print(f"Temizlikten sonra eksik değer: {df.isnull().sum().sum()}, kalan model: {len(df)}")

# 5. Aykırı değerler: IQR yöntemiyle model boyutuna baktım
q1, q3 = df["parametre"].quantile([0.25, 0.75])
ust_sinir = q3 + 1.5 * (q3 - q1)
print("\n--- AYKIRI DEĞERLER (model boyutu) ---")
print(f"Üst sınır: {ust_sinir:.1f} milyar parametre")
print(f"Sınırı aşan model: {(df['parametre'] > ust_sinir).sum()}, en büyüğü: {df['parametre'].max():.0f} milyar")
print("Bunlar hata değil, gerçekten büyük modeller. Silmek yerine logaritma alarak etkilerini azalttım.")

# 6. Yeni öznitelikler
df["log_parametre"] = np.log10(df["parametre"])
df["model_yasi_ay"] = (son_tarih - df["yukleme_tarihi"]).dt.days / 30             # model ne kadar eski?
df["isimde_instruct"] = df["model_adi"].str.contains("instruct|chat|-it", case=False).astype(int)  # talimatla eğitilmiş mi?

# 7. Kategorik değişkenleri sayıya çevirme (One-Hot Encoding)
# 60'tan fazla mimari var, en sık geçen 5 tanesini bırakıp diğerlerini tek grupta topladım
sik_mimariler = df["mimari"].value_counts().drop("Diger", errors="ignore").head(5).index
df["mimari"] = df["mimari"].where(df["mimari"].isin(sik_mimariler), "Diger").str.replace("ForCausalLM", "")

y = df["puan"]
X = df[["log_parametre", "model_yasi_ay", "isimde_instruct", "moe", "sohbet_sablonu", "resmi_saglayici",
        "tur", "mimari", "hassasiyet"]]
X = pd.get_dummies(X, columns=["tur", "mimari", "hassasiyet"], drop_first=True).astype(float)
print(f"\nOne-Hot Encoding sonrası öznitelik sayısı: {X.shape[1]}")

# 8. Veriyi train (%60), validation (%20) ve test (%20) olarak ayırma
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)
print(f"Train: {len(X_train)}, validation: {len(X_val)}, test: {len(X_test)}")

# 9. Ölçekleme: fit işlemini sadece train verisinde yaptım, yoksa test verisinden bilgi sızardı
scaler = StandardScaler().set_output(transform="pandas")
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Puanla en çok ilişkili öznitelikler (artı: arttıkça puan artıyor, eksi: arttıkça puan düşüyor)
korelasyon = X_train.corrwith(y_train).sort_values(key=abs, ascending=False)
print("\n--- PUANLA KORELASYON ---")
print(korelasyon.head(6).round(2))

# 10. Öznitelik seçimi: Lasso işe yaramayan özniteliklerin katsayısını 0 yapıyor, onları çıkardım
lasso_secici = Lasso(alpha=0.1).fit(X_train, y_train)
secilenler = X_train.columns[lasso_secici.coef_ != 0].tolist()
elenenler = [s for s in X_train.columns if s not in secilenler]
print("\n--- ÖZNİTELİK SEÇİMİ (Lasso) ---")
print(f"Seçilen ({len(secilenler)}): {secilenler}")
print(f"Elenen ({len(elenenler)}): {elenenler}")
X_train, X_val, X_test = X_train[secilenler], X_val[secilenler], X_test[secilenler]

# 11. Dört modeli eğitip karşılaştırma
modeller = {
    "Linear Regression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "SVR": SVR(C=10),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
}
kfold = KFold(n_splits=5, shuffle=True, random_state=42)

val_sonuclari = {}
for ad, model in modeller.items():
    model.fit(X_train, y_train)
    val_sonuclari[ad] = metrikleri_hesapla(y_val, model.predict(X_val))
    # Sonuç tek bir bölmeye bağlı kalmasın diye 5 katlı çapraz doğrulama da yaptım
    val_sonuclari[ad]["CV R2"] = cross_val_score(model, X_train, y_train, cv=kfold, scoring="r2").mean()

val_tablosu = pd.DataFrame(val_sonuclari).T.sort_values("RMSE")
print("\n--- VALIDATION SONUÇLARI ---")
print(val_tablosu.round(3))
en_iyi_ad = val_tablosu.index[0]
print(f"En düşük hata: {en_iyi_ad}")

# 12. En iyi model için Grid Search ile hiperparametre ayarlama
parametreler = {
    "Linear Regression": {"fit_intercept": [True, False]},
    "Ridge": {"alpha": [0.1, 1, 10, 100]},
    "SVR": {"C": [1, 10, 100], "gamma": ["scale", 0.01, 0.1]},
    "Random Forest": {"max_depth": [10, 20, None], "min_samples_leaf": [1, 5], "max_features": [0.5, 1.0]},
}
arama = GridSearchCV(modeller[en_iyi_ad], parametreler[en_iyi_ad], cv=kfold, scoring="neg_root_mean_squared_error")
arama.fit(X_train, y_train)
en_iyi_model = arama.best_estimator_
ayarli_val = metrikleri_hesapla(y_val, en_iyi_model.predict(X_val))

print("\n--- HİPERPARAMETRE AYARLAMA (Grid Search) ---")
print(f"En iyi ayarlar: {arama.best_params_}")
print(f"Validation RMSE: ayardan önce {val_tablosu.loc[en_iyi_ad, 'RMSE']:.3f}, ayardan sonra {ayarli_val['RMSE']:.3f}")

# 13. Seçilen modeli test verisinde deneme
y_test_tahmin = en_iyi_model.predict(X_test)
test_sonucu = metrikleri_hesapla(y_test, y_test_tahmin)
# Model gerçekten işe yarıyor mu görmek için: her modele ortalama puanı verseydim ne olurdu?
ortalama_sonucu = metrikleri_hesapla(y_test, np.full(len(y_test), y_train.mean()))

print(f"\n--- TEST SONUÇLARI ({en_iyi_ad}) ---")
for metrik, deger in test_sonucu.items():
    print(f"{metrik}: {deger:.3f}")
print(f"Her modele ortalama puanı verseydim MAE: {ortalama_sonucu['MAE']:.3f}")

# 14. Sınırlılık kontrolü: aynı kişinin yüklediği modeller birbirine benziyor
# GroupKFold ile modeli, eğitimde hiç görmediği kişilerin modellerinde denedim
yukleyen = df.loc[X_train.index, "model_adi"].str.split("/").str[0]
normal_mae = -cross_val_score(en_iyi_model, X_train, y_train, cv=kfold, scoring="neg_mean_absolute_error").mean()
yeni_kisi_mae = -cross_val_score(
    en_iyi_model, X_train, y_train, groups=yukleyen, cv=GroupKFold(n_splits=5), scoring="neg_mean_absolute_error"
).mean()
print("\n--- SINIRLILIK KONTROLÜ (çapraz doğrulama MAE) ---")
print(f"Rastgele bölünce: {normal_mae:.3f}")
print(f"Hiç görmediği kişilerin modellerinde: {yeni_kisi_mae:.3f}")

# 15. Bonus, açıklanabilirlik: bir özniteliği karıştırınca hata ne kadar artıyorsa o öznitelik o kadar önemli
onem = permutation_importance(
    en_iyi_model, X_test, y_test, n_repeats=10, random_state=42, scoring="neg_mean_absolute_error"
)
onem_tablosu = pd.Series(onem.importances_mean, index=X_test.columns).sort_values(ascending=False)
print("\n--- ÖZNİTELİK ÖNEMİ (karıştırılınca MAE kaç puan artıyor) ---")
print(onem_tablosu.head(8).round(2))

# 16. Grafikler
plt.figure(figsize=(6, 5))
plt.scatter(y_test, y_test_tahmin, s=12, alpha=0.5, color="#2a78d6")
sinirlar = [0, max(y_test.max(), y_test_tahmin.max()) + 2]
plt.plot(sinirlar, sinirlar, color="#555555", linewidth=1, linestyle="--", label="Kusursuz tahmin")
plt.title("Gerçek puan ve tahmin edilen puan (test verisi)")
plt.xlabel("Gerçek puan")
plt.ylabel("Tahmin edilen puan")
plt.legend()
plt.tight_layout()
plt.savefig(KLASOR / "gercek_tahmin.png", dpi=120)
plt.close()

plt.figure(figsize=(7, 4))
onem_tablosu.head(8).iloc[::-1].plot.barh(color="#2a78d6")
plt.title("Tahminde en önemli öznitelikler")
plt.xlabel("Karıştırılınca MAE artışı (puan)")
plt.tight_layout()
plt.savefig(KLASOR / "oznitelik_onemi.png", dpi=120)
plt.close()

# 17. Sonuç yorumum
print("\n--- YORUM ---")
print(
    f"Dört model denedim, en iyi sonucu {en_iyi_ad} verdi. Test verisinde puanı ortalama "
    f"{test_sonucu['MAE']:.1f} puan hatayla tahmin etti (R2: {test_sonucu['R2']:.2f}). "
    f"Her modele ortalama puanı verseydim hata {ortalama_sonucu['MAE']:.1f} puan olurdu."
)
print(f"En önemli üç öznitelik: {', '.join(onem_tablosu.index[:3])}.")
print(
    f"Sınırlılık: hiç görmediği kişilerin modellerinde hata {normal_mae:.1f} puandan {yeni_kisi_mae:.1f} puana çıkıyor, "
    f"yani model tanımadığı modellerde daha az güvenilir."
)
