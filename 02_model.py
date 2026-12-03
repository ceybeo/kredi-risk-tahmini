"""ADIM 2: Ön işleme, model karşılaştırma, hiperparametre ayarı, metrikler."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd, numpy as np, joblib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             f1_score, recall_score, precision_score, accuracy_score, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance

RS = 42
# ---------- 1) TEMİZLİK ----------
df = pd.read_csv("credit_risk_dataset.csv")
n0 = len(df)
df = df.drop_duplicates()
df = df[(df.person_age <= 80) & (df.person_emp_length.fillna(0) <= 60) & (df.person_income <= 1_000_000)]
print(f"Temizlik: {n0} -> {len(df)} satır")

X = df.drop(columns="loan_status"); y = df["loan_status"]
num = X.select_dtypes("number").columns.tolist()
cat = X.select_dtypes(exclude="number").columns.tolist()

# ---------- 2) EĞİTİM / TEST AYRIMI ----------
# Sızıntıyı önlemek için eksik doldurma/ölçekleme SADECE eğitim verisinden öğrenilir (Pipeline içinde)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
print("Eğitim:", X_tr.shape, " Test:", X_te.shape, " temerrüt oranı:", round(y_tr.mean(), 3), round(y_te.mean(), 3))

def pipe(model, scale=True):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler() if scale else "passthrough")]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    return Pipeline([("pre", pre), ("model", model)])

models = {
    "Lojistik Regresyon": pipe(LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RS)),
    "Karar Ağacı":        pipe(DecisionTreeClassifier(class_weight="balanced", random_state=RS), scale=False),
    "Random Forest":      pipe(RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=RS), scale=False),
    "Gradient Boosting":  pipe(HistGradientBoostingClassifier(random_state=RS), scale=False),
}

# ---------- 3) AYNI KOŞULLARDA KARŞILAŞTIRMA (5 katlı çapraz doğrulama) ----------
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}
rows = []
for name, m in models.items():
    r = cross_validate(m, X_tr, y_tr, cv=cv, scoring=scoring, return_train_score=True, n_jobs=-1)
    rows.append({"Model": name, **{k: r[f"test_{k}"].mean() for k in scoring},
                 "train_f1": r["train_f1"].mean()})
cmp1 = pd.DataFrame(rows).set_index("Model").round(3)
print("\n=== Varsayılan ayarlarla karşılaştırma (CV ortalaması) ===\n", cmp1.to_string())
cmp1.to_csv("sonuc_karsilastirma_varsayilan.csv")

# ---------- 4) HİPERPARAMETRE AYARI (GridSearchCV, ölçüt: F1) ----------
grids = {
    "Lojistik Regresyon": {"model__C": [0.01, 0.1, 1, 10]},
    "Karar Ağacı": {"model__max_depth": [3, 5, 8, 12, None], "model__min_samples_leaf": [1, 20, 50]},
    "Random Forest": {"model__max_depth": [8, 12, 20], "model__min_samples_leaf": [1, 5, 20]},
    "Gradient Boosting": {"model__learning_rate": [0.05, 0.1], "model__max_depth": [3, None], "model__max_iter": [100, 300]},
}
tuned, rows = {}, []
for name, m in models.items():
    gs = GridSearchCV(m, grids[name], scoring="f1", cv=cv, n_jobs=-1, return_train_score=True)
    gs.fit(X_tr, y_tr)
    i = gs.best_index_
    tuned[name] = gs.best_estimator_
    rows.append({"Model": name, "en_iyi_parametre": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                 "CV_egitim_F1": round(gs.cv_results_["mean_train_score"][i], 3),
                 "CV_dogrulama_F1": round(gs.best_score_, 3)})
tun = pd.DataFrame(rows).set_index("Model")
print("\n=== GridSearchCV sonuçları ===\n", tun.to_string())
tun.to_csv("sonuc_hiperparametre.csv")

# ---------- 5) TEST SETİNDE NİHAİ SONUÇ ----------
rows = []
for name, m in tuned.items():
    p = m.predict(X_te); pr = m.predict_proba(X_te)[:, 1]
    rows.append({"Model": name, "accuracy": accuracy_score(y_te, p), "precision": precision_score(y_te, p),
                 "recall": recall_score(y_te, p), "f1": f1_score(y_te, p), "roc_auc": roc_auc_score(y_te, pr),
                 "train_f1": f1_score(y_tr, m.predict(X_tr))})
te = pd.DataFrame(rows).set_index("Model").round(3)
print("\n=== TEST seti sonuçları (ayarlanmış modeller) ===\n", te.to_string())
te.to_csv("sonuc_test.csv")

best = te["f1"].idxmax(); bm = tuned[best]
print("\nEn iyi model (test F1):", best)
print(classification_report(y_te, bm.predict(X_te), target_names=["Ödedi", "Temerrüt"]))
joblib.dump({"model": bm, "num": num, "cat": cat, "ad": best}, "kredi_modeli.joblib")

# ---------- 6) GRAFİKLER ----------
fig, ax = plt.subplots(figsize=(5, 4.5))
ConfusionMatrixDisplay(confusion_matrix(y_te, bm.predict(X_te)), display_labels=["Ödedi", "Temerrüt"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion Matrix – {best}"); fig.tight_layout(); fig.savefig("grafikler/05_confusion.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
te[["accuracy", "precision", "recall", "f1", "roc_auc"]].plot.bar(ax=ax, rot=15, colormap="Blues_r", edgecolor="k")
ax.set_ylim(0, 1); ax.set_title("Test seti: model karşılaştırması"); ax.legend(loc="lower right", ncol=3, fontsize=8)
fig.tight_layout(); fig.savefig("grafikler/06_model_karsilastirma.png", dpi=130); plt.close(fig)

pi = permutation_importance(bm, X_te, y_te, scoring="f1", n_repeats=5, random_state=RS, n_jobs=-1)
imp = pd.Series(pi.importances_mean, index=X_te.columns).sort_values()
fig, ax = plt.subplots(figsize=(7, 4.5)); imp.plot.barh(ax=ax, color="#1d4ed8")
ax.set_title("Öznitelik önemi (permutation importance, F1 düşüşü)"); fig.tight_layout()
fig.savefig("grafikler/07_oznitelik_onemi.png", dpi=130); plt.close(fig)
print("\nÖznitelik önemi:\n", imp.sort_values(ascending=False).round(4).to_string())
