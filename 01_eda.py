"""ADIM 1: Veriyi tanıma (EDA) ve temizlik kararları."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
df = pd.read_csv("credit_risk_dataset.csv")

print("Boyut:", df.shape)
print("\nEksik değerler:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nTekrar eden satır:", df.duplicated().sum())
print("\nAykırı değer kontrolü:")
print("  yaş > 80       :", (df.person_age > 80).sum())
print("  çalışma yılı>60:", (df.person_emp_length > 60).sum())
print("  gelir > 1 milyon:", (df.person_income > 1_000_000).sum())

# 1) Hedef değişken dağılımı
fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x="loan_status", data=df, ax=ax, palette=["#1d4ed8", "#dc2626"], hue="loan_status", legend=False)
ax.set_xticklabels(["Ödedi (0)", "Temerrüt (1)"]); ax.set_xlabel(""); ax.set_title("Hedef değişken dağılımı")
fig.tight_layout(); fig.savefig("grafikler/01_hedef.png", dpi=130); plt.close(fig)

# 2) Kredi notuna (loan_grade) göre temerrüt oranı
fig, ax = plt.subplots(figsize=(6, 4))
(df.groupby("loan_grade").loan_status.mean() * 100).plot.bar(ax=ax, color="#1d4ed8")
ax.set_ylabel("Temerrüt oranı (%)"); ax.set_title("Kredi derecesine göre temerrüt")
fig.tight_layout(); fig.savefig("grafikler/02_derece.png", dpi=130); plt.close(fig)

# 3) Gelir dağılımı (aykırılar dışarıda)
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(df[df.person_income < 200_000], x="person_income", bins=40, ax=ax, color="#1d4ed8")
ax.set_title("Yıllık gelir dağılımı (<200bin)")
fig.tight_layout(); fig.savefig("grafikler/03_gelir.png", dpi=130); plt.close(fig)

# 4) Korelasyon ısı haritası
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Korelasyon matrisi")
fig.tight_layout(); fig.savefig("grafikler/04_korelasyon.png", dpi=130); plt.close(fig)

print("\nTemerrüt oranı - kategorilere göre:")
for c in ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]:
    print((df.groupby(c).loan_status.mean() * 100).round(1).to_string(), "\n")
