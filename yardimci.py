"""Streamlit'ten bağımsız yardımcı fonksiyonlar: model yükleme ve tahmin açıklama."""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingClassifier

CSV = "credit_risk_dataset.csv"
MODEL_DOSYASI = "kredi_modeli.joblib"
# 02_model.py içindeki GridSearchCV'nin bulduğu en iyi ayarlar
EN_IYI_AYAR = dict(learning_rate=0.05, max_depth=None, max_iter=300, random_state=42)

OZNITELIK_ADLARI = {
    "person_age": "Yaş", "person_income": "Yıllık gelir", "person_home_ownership": "Ev durumu",
    "person_emp_length": "Çalışma süresi", "loan_intent": "Kredi amacı", "loan_grade": "Kredi derecesi",
    "loan_amnt": "Kredi tutarı", "loan_int_rate": "Faiz oranı",
    "loan_percent_income": "Kredi/gelir oranı", "cb_person_default_on_file": "Geçmiş temerrüt kaydı",
    "cb_person_cred_hist_length": "Kredi geçmişi uzunluğu",
}


def veriyi_temizle(df):
    """02_model.py ile aynı temizlik adımları."""
    df = df.drop_duplicates()
    return df[(df.person_age <= 80) & (df.person_emp_length.fillna(0) <= 60) & (df.person_income <= 1_000_000)]


def _yeniden_egit(df):
    X, y = df.drop(columns="loan_status"), df["loan_status"]
    num = X.select_dtypes("number").columns.tolist()
    cat = X.select_dtypes(exclude="number").columns.tolist()
    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    m = Pipeline([("pre", pre), ("model", HistGradientBoostingClassifier(**EN_IYI_AYAR))])
    return m.fit(X, y)


def model_yukle():
    """Kayıtlı modeli yükler; scikit-learn sürümü farklıysa CSV'den yeniden eğitir."""
    df = veriyi_temizle(pd.read_csv(CSV))
    model = None
    if os.path.exists(MODEL_DOSYASI):
        try:
            model = joblib.load(MODEL_DOSYASI)["model"]
            model.predict_proba(df.drop(columns="loan_status").head(2))
        except Exception:
            model = None
    if model is None:
        model = _yeniden_egit(df)
    return model, df


def referans_degerler(df):
    """Her öznitelik için 'tipik' değer: sayısal -> medyan, kategorik -> en sık görülen."""
    X = df.drop(columns="loan_status")
    return {c: (X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]) for c in X.columns}


def tahmin_et(model, basvuru: dict) -> float:
    return float(model.predict_proba(pd.DataFrame([basvuru]))[0, 1])


def aciklama_hesapla(model, basvuru: dict, referans: dict, n_perm: int = 40, seed: int = 0) -> pd.DataFrame:
    """Shapley değerleri (SHAP'in dayandığı fikir), Monte Carlo yöntemiyle tahmin edilir.

    Fikir: Başvuruyu 'tipik başvuran' (referans) ile karşılaştırırız. Öznitelikleri rastgele bir sırayla
    tipik değerden gerçek değere çevirip her adımda riskin ne kadar değiştiğine bakarız. Birçok rastgele
    sıranın ortalaması, her özniteliğin riske katkısını verir. Pozitif = riski artırıyor, negatif = azaltıyor.
    Toplam etki = (bu başvurunun riski) - (tipik başvuranın riski)."""
    rng = np.random.default_rng(seed)
    keys = list(basvuru)
    satirlar, kayit = [], []          # kayit: (permütasyon no, adım no, eklenen öznitelik)
    for _ in range(n_perm):
        sira = rng.permutation(keys)
        cur = dict(referans)
        satirlar.append(dict(cur)); kayit.append(None)
        for k in sira:
            cur[k] = basvuru[k]
            satirlar.append(dict(cur)); kayit.append(k)
    p = model.predict_proba(pd.DataFrame(satirlar))[:, 1]
    katki = {k: 0.0 for k in keys}
    for j in range(1, len(p)):
        if kayit[j] is not None:
            katki[kayit[j]] += p[j] - p[j - 1]
    out = pd.DataFrame({"Öznitelik": [OZNITELIK_ADLARI.get(k, k) for k in keys],
                        "Etki": [katki[k] / n_perm for k in keys]})
    return out.sort_values("Etki").reset_index(drop=True)
