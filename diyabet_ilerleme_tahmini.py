"""
Makine Öğrenmesi Final Ödev - Diyabet Hastalık İlerlemesi Tahmini

Amaç:
    Hastaların başlangıç ölçümlerinden (vücut kitle indeksi, tansiyon, kan değerleri)
    bir yıl sonraki hastalık ilerleme skorunu tahmin eden uçtan uca bir REGRESYON
    projesi kurmak.

Kullanılan kütüphaneler:
    numpy, pandas, matplotlib, scikit-learn

Çalıştırma:
    pip install -r requirements.txt
    python diyabet_ilerleme_tahmini.py

Veri seti:
    scikit-learn içindeki "diabetes" veri seti (442 hasta). İnternet gerekmez.
    Grafikler "ciktilar" klasörüne kaydedilir.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Grafikleri ekrana açmadan dosyaya kaydet
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_diabetes
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LassoCV, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

TOHUM = 42
CIKTI = Path(__file__).with_name("ciktilar")
HEDEF = "ilerleme"
KATEGORIK = ["cinsiyet", "vki_grubu"]

SUTUN_ADLARI = {
    "age": "yas",
    "sex": "cinsiyet",
    "bmi": "vki",
    "bp": "tansiyon",
    "s1": "toplam_kolesterol",
    "s2": "ldl",
    "s3": "hdl",
    "s4": "kolesterol_hdl_orani",
    "s5": "log_trigliserit",
    "s6": "kan_sekeri",
    "target": HEDEF,
}

# Grid Search'te her model için denenecek değerler
PARAMETRELER = {
    "Linear Regression": {"model__fit_intercept": [True, False]},
    "Ridge": {"model__alpha": [0.1, 1, 3, 10, 30, 100, 300]},
    "Lasso": {"model__alpha": [0.01, 0.1, 0.5, 1, 2, 4, 8]},
    "Random Forest": {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 10]},
    "SVR": {"model__C": [1, 10, 50, 100, 300], "model__epsilon": [1, 5, 15, 30]},
}


def baslik(metin):
    print(f"\n{'=' * 72}\n{metin}\n{'=' * 72}")


def grafik_kaydet(ad):
    plt.tight_layout()
    plt.savefig(CIKTI / ad, dpi=120)
    plt.close()


def veri_oku():
    """Veriyi ölçeklenmemiş (gerçek birimlerdeki) haliyle okur."""
    df = load_diabetes(as_frame=True, scaled=False).frame.rename(columns=SUTUN_ADLARI)
    # Cinsiyet veri setinde 1/2 olarak kodlu; sayı değil kategori olduğu için metne çevrilir.
    df["cinsiyet"] = df["cinsiyet"].astype(int).map({1: "grup_1", 2: "grup_2"})
    return df


def oznitelik_uret(df):
    df = df.copy()
    df["ldl_hdl_orani"] = df["ldl"] / df["hdl"]
    df["vki_tansiyon"] = df["vki"] * df["tansiyon"] / 100
    # Dünya Sağlık Örgütü vücut kitle indeksi sınırları
    df["vki_grubu"] = pd.cut(
        df["vki"], [0, 25, 30, np.inf], labels=["normal_alti", "fazla_kilolu", "obez"], right=False
    ).astype(str)
    return df


def iqr_sinirlari(seri):
    q1, q3 = seri.quantile([0.25, 0.75])
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def on_isleyici(sayisal):
    """Sayısal: medyan doldurma + ölçekleme. Kategorik: en sık değer + One-Hot."""
    return ColumnTransformer(
        [
            ("sayisal", Pipeline([("doldur", SimpleImputer(strategy="median")), ("olcekle", StandardScaler())]), sayisal),
            (
                "kategorik",
                Pipeline(
                    [
                        ("doldur", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                KATEGORIK,
            ),
        ],
        verbose_feature_names_out=False,
    )


def metrikler(y, tahmin):
    mse = mean_squared_error(y, tahmin)
    return {"MAE": mean_absolute_error(y, tahmin), "MSE": mse, "RMSE": np.sqrt(mse), "R2": r2_score(y, tahmin)}


def main():
    CIKTI.mkdir(exist_ok=True)

    # Soru 2-3: Veri seti, problem ve hedef
    df = veri_oku()
    baslik("1) PROBLEM")
    print("Problem türü : Regresyon (hedef sürekli bir sayı)")
    print("Hedef        : ilerleme = bir yıl sonraki hastalık ilerleme skoru (yüksek = daha kötü)")

    # Soru 4: İnceleme
    baslik("2) VERİ İNCELEME")
    print(df.head().to_string())
    print(f"\nSatır: {df.shape[0]}, Sütun: {df.shape[1]}\n\nVeri tipleri:\n{df.dtypes}")
    print("\nTemel istatistikler:")
    print(df.describe().T.round(2).to_string())

    # Soru 5: Eksik değerler
    baslik("3) EKSİK VE TEKRARLI KAYIT KONTROLÜ")
    print(f"Toplam eksik değer: {int(df.isna().sum().sum())}, tekrarlı satır: {int(df.duplicated().sum())}")
    print("Eksik değer yok. Yeni veride eksik gelebileceği için pipeline'a medyan/mod doldurma eklendi.")

    # Soru 9: Öznitelik üretme
    baslik("4) ÖZNİTELİK MÜHENDİSLİĞİ")
    df = oznitelik_uret(df)
    print("ldl_hdl_orani = ldl / hdl                 (kötü / iyi kolesterol dengesi)")
    print("vki_tansiyon  = vki * tansiyon / 100      (iki riskin birlikte yüksek olması)")
    print("vki_grubu     = vki değerinin normal ve altı / fazla kilolu / obez grubu")
    print("\nVKİ grubuna göre ortalama ilerleme:")
    print(df.groupby("vki_grubu")[HEDEF].agg(["count", "mean"]).round(1))

    # Soru 11: %60 train, %20 validation, %20 test
    X, y = df.drop(columns=HEDEF), df[HEDEF]
    X_gecici, X_test, y_gecici, y_test = train_test_split(X, y, test_size=0.20, random_state=TOHUM)
    X_train, X_val, y_train, y_val = train_test_split(X_gecici, y_gecici, test_size=0.25, random_state=TOHUM)
    baslik("5) TRAIN / VALIDATION / TEST")
    print(f"Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
    print("Hedef sürekli olduğu için stratify kullanılmadı.")

    # Soru 7: Aykırı değerler (sınırlar yalnızca train verisinden hesaplanır)
    baslik("6) AYKIRI DEĞER ANALİZİ (IQR)")
    sayisal = [s for s in X.columns if s not in KATEGORIK]
    sinirlar = {s: iqr_sinirlari(X_train[s]) for s in sayisal}
    print(
        pd.DataFrame(
            {
                s: {"alt": a, "ust": u, "train_aykiri": int(((X_train[s] < a) | (X_train[s] > u)).sum())}
                for s, (a, u) in sinirlar.items()
            }
        ).T.round(2).to_string()
    )
    print("\nDeğerler tıbben mümkün olduğu için satır silinmedi; IQR sınırlarına çekildi (sınırlandırma).")
    X_train[sayisal].plot(kind="box", subplots=True, layout=(3, 4), figsize=(13, 8), sharex=False)
    plt.suptitle("Sınırlandırma öncesi dağılımlar (train)")
    grafik_kaydet("aykiri_degerler.png")
    alt = pd.Series({s: a for s, (a, _) in sinirlar.items()})
    ust = pd.Series({s: u for s, (_, u) in sinirlar.items()})
    X_train, X_val, X_test = (
        parca.assign(**parca[sayisal].clip(alt, ust, axis=1)) for parca in (X_train, X_val, X_test)
    )

    # Soru 10: Öznitelik seçimi (korelasyon incelemesi + Lasso)
    baslik("7) ÖZNİTELİK SEÇİMİ")
    korelasyon = X_train[sayisal].corrwith(y_train).sort_values(key=abs, ascending=False)
    print("Hedefle korelasyon (train):")
    print(korelasyon.round(3))
    donusturucu = on_isleyici(sayisal).set_output(transform="pandas")
    Z = donusturucu.fit_transform(X_train)
    lasso = LassoCV(cv=5, random_state=TOHUM, max_iter=20000).fit(Z, y_train)
    katsayi = pd.Series(lasso.coef_, index=Z.columns)
    secilen = [s for s in sayisal if katsayi[s] != 0]
    elenen = [s for s in sayisal if katsayi[s] == 0]
    print(f"\nLasso ile seçilen sayısal değişkenler: {secilen}")
    print(f"Elenenler: {elenen}")
    print("Kategorik değişkenler modelde tutuldu.")

    # Soru 6, 8, 12, 13: Encoding + ölçekleme + modeller
    baslik("8) MODEL KARŞILAŞTIRMASI")
    modeller = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=1.0, max_iter=20000),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=TOHUM, n_jobs=-1),
        "SVR": SVR(C=50),
    }
    kat = KFold(n_splits=5, shuffle=True, random_state=TOHUM)
    borular, satirlar = {}, {}
    for ad, model in modeller.items():
        boru = Pipeline([("on_isleme", on_isleyici(secilen)), ("model", model)])
        cv = -cross_val_score(boru, X_train, y_train, cv=kat, scoring="neg_root_mean_squared_error")
        borular[ad] = boru.fit(X_train, y_train)
        satirlar[ad] = {**metrikler(y_val, boru.predict(X_val)), "CV_RMSE": cv.mean(), "CV_std": cv.std()}
    tablo = pd.DataFrame(satirlar).T.sort_values("RMSE")
    print("Validation metrikleri ve train üzerinde 5 katlı çapraz doğrulama:")
    print(tablo.round(3).to_string())
    en_iyi = tablo.index[0]
    print(f"\nValidation RMSE'ye göre seçilen model: {en_iyi}")

    # Soru 14: Hiperparametre ayarlama
    baslik(f"9) GRID SEARCH - {en_iyi}")
    arama = GridSearchCV(
        borular[en_iyi], PARAMETRELER[en_iyi], cv=kat, scoring="neg_root_mean_squared_error", n_jobs=-1
    ).fit(X_train, y_train)
    ayarli_val = metrikler(y_val, arama.predict(X_val))
    print(f"En iyi parametreler   : {arama.best_params_}")
    print(f"CV RMSE               : {tablo.loc[en_iyi, 'CV_RMSE']:.2f} -> {-arama.best_score_:.2f}")
    print(f"Validation RMSE       : {tablo.loc[en_iyi, 'RMSE']:.2f} -> {ayarli_val['RMSE']:.2f}")

    if ayarli_val["RMSE"] > tablo.loc[en_iyi, "RMSE"]:
        print("Çapraz doğrulama biraz iyileşti ama validation kötüleşti; ayarlamanın net bir kazancı yok.")
        print("Tek bir validation bölmesi yerine 5 katın ortalamasına güvenildiği için ayarlı model kullanıldı.")

    # Soru 15: Seçilen model train + validation ile yeniden eğitilir, test bir kez kullanılır
    X_son, y_son = pd.concat([X_train, X_val]), pd.concat([y_train, y_val])
    son_model = arama.best_estimator_.fit(X_son, y_son)
    tahmin = son_model.predict(X_test)
    test = metrikler(y_test, tahmin)
    temel = metrikler(y_test, DummyRegressor().fit(X_son, y_son).predict(X_test))
    baslik("10) TEST SONUCU")
    print(pd.DataFrame({f"{en_iyi} (ayarlı)": test, "Hep ortalama tahmin": temel}).round(3).to_string())
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, tahmin, alpha=0.7)
    uclar = [y_test.min(), y_test.max()]
    plt.plot(uclar, uclar, "r--", label="Mükemmel tahmin")
    plt.xlabel("Gerçek ilerleme")
    plt.ylabel("Tahmin edilen ilerleme")
    plt.title("Test verisi: gerçek ve tahmin")
    plt.legend()
    grafik_kaydet("gercek_tahmin.png")

    # Soru 17 (bonus): Permütasyon önemi - değişken karıştırılınca hata ne kadar artıyor?
    baslik("11) AÇIKLANABİLİRLİK (BONUS)")
    kullanilan = secilen + KATEGORIK
    onem = permutation_importance(
        son_model, X_test[kullanilan], y_test, n_repeats=30, random_state=TOHUM, scoring="neg_root_mean_squared_error"
    )
    onem = pd.Series(onem.importances_mean, index=kullanilan).sort_values(ascending=False)
    print("Permütasyon önemi (değişken karıştırılınca test RMSE artışı):")
    print(onem.round(2))
    if hasattr(son_model["model"], "coef_") and np.ndim(son_model["model"].coef_) == 1:
        adlar = son_model["on_isleme"].get_feature_names_out()
        print("\nStandartlaştırılmış katsayılar:")
        print(pd.Series(son_model["model"].coef_, index=adlar).sort_values(key=abs, ascending=False).round(2))
    onem[::-1].plot(kind="barh", figsize=(8, 5), title="Değişken önemi (test RMSE artışı)")
    grafik_kaydet("degisken_onemi.png")

    # Soru 16: Yorum
    baslik("12) YORUM")
    print(f"- En iyi model: {en_iyi}. Test RMSE {test['RMSE']:.1f}, R2 {test['R2']:.2f}.")
    print(f"- Hep ortalamayı tahmin etmeye göre RMSE %{(1 - test['RMSE'] / temel['RMSE']) * 100:.0f} daha düşük.")
    print(f"- En önemli değişkenler: {', '.join(onem.index[:3])}.")
    print(f"- Validation'da en iyi ve en kötü model arasında {tablo['RMSE'].max() - tablo['RMSE'].min():.1f} RMSE fark var;")
    print(f"  çapraz doğrulama sapması ise yaklaşık {tablo.loc[en_iyi, 'CV_std']:.1f}. Yani üstünlük kesin değil.")
    print("- vki_tansiyon, vki ve tansiyondan üretildiği için bunlarla güçlü ilişkilidir. Bu yüzden tansiyon")
    print("  gibi değişkenlerin katsayı işareti tek başına yorumlanmamalı; etkileri birlikte düşünülmeli.")
    print("- Sınırlılıklar: veri küçük (442 hasta), değişken sayısı az, kan değerleri birbiriyle ilişkili.")
    print("  Model tıbbi karar vermek için kullanılamaz; önem sıralaması neden-sonuç göstermez.")


if __name__ == "__main__":
    main()
