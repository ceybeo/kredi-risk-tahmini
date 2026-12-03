import math
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.model_selection import train_test_split
from yardimci import model_yukle, referans_degerler, tahmin_et, aciklama_hesapla, OZNITELIK_ADLARI

# Açık (beyaz) tema ayarı: ilk çalıştırmada dosya oluşturulur, uygulamayı bir kez kapatıp açmak gerekir
if not os.path.exists(".streamlit/config.toml"):
    os.makedirs(".streamlit", exist_ok=True)
    with open(".streamlit/config.toml", "w") as f:
        f.write('[theme]\nbase = "light"\nprimaryColor = "#1f3a5f"\n')

st.set_page_config(page_title="Kredi başvuru değerlendirme", layout="wide")

# Grafiklerdeki büyütme (tam ekran) düğmelerini gizler
st.markdown("""
<style>
[data-testid="stElementToolbar"], [data-testid="StyledFullScreenButton"], button[title="View fullscreen"] { display: none !important; }
</style>
""", unsafe_allow_html=True)


# Form alanlarının varsayılan değerleri (widget anahtarlarıyla birlikte)
VARSAYILAN = {
    "f_yas": 30, "f_gelir": 60000, "f_ev": "RENT", "f_calisma": 4,
    "f_amac": "EDUCATION", "f_derece": "B", "f_tutar": 10000, "f_faiz": 11.0,
    "f_gecmis": "N", "f_kredi_gecmisi": 5,
}
PLOTLY_AYAR = {"displayModeBar": False}     # plotly araç çubuğunu (yakınlaştırma, büyütme) gizler
# 02_model.py'nin test seti çıktıları (etkileşimli grafikleri çizmek için)
CONFUSION = [[5041, 21], [371, 1047]]      # satır: gerçek (Ödedi, Temerrüt), sütun: tahmin (Ödedi, Temerrüt)
ONEM = {                                    # permutation importance: karıştırılınca F1'deki düşüş
    "loan_percent_income": 0.2690, "person_home_ownership": 0.1747, "loan_intent": 0.1370,
    "loan_grade": 0.1212, "person_income": 0.0998, "loan_int_rate": 0.0849, "person_emp_length": 0.0470,
    "person_age": 0.0360, "loan_amnt": 0.0062, "cb_person_cred_hist_length": 0.0008, "cb_person_default_on_file": 0.0000,
}


def sayi(n):
    """Sayıyı Türkçe biçimde yazar: 32581 -> 32.581"""
    return f"{n:,}".replace(",", ".")


@st.cache_data
def ham_satir_sayisi():
    return len(pd.read_csv("credit_risk_dataset.csv"))


def forma_cevir(r):
    """Veri setinden gelen bir satırı form alanlarının değerlerine çevirir (kaydırıcı sınırlarına uygun tipler)."""
    return {
        "f_yas": int(r.person_age), "f_gelir": int(r.person_income), "f_ev": r.person_home_ownership,
        "f_calisma": int(r.person_emp_length), "f_amac": r.loan_intent, "f_derece": r.loan_grade,
        "f_tutar": int(r.loan_amnt), "f_faiz": round(float(r.loan_int_rate), 1),
        "f_gecmis": r.cb_person_default_on_file, "f_kredi_gecmisi": int(r.cb_person_cred_hist_length),
    }


def ornekleri_bul(model, df):
    """Veri setinden gerçek 4 başvuru seçer (modelin de gerçekle aynı fikirde olduğu net örnekler).
    Her örnekte kararı farklı etkenler belirler:
      Çıkar 1   : A derecesi, düşük faiz ve küçük kredi
      Çıkar 2   : D derecesi ve yüksek faiz var ama yüksek gelirli ev sahibi (ev durumu riski düşürür)
      Çıkmaz 1  : F derecesi ve yüksek faiz
      Çıkmaz 2  : derecesi iyi/orta ama kredi, gelirine göre çok büyük (kredi/gelir oranı riski artırır)"""
    d = df.copy()
    d["risk"] = model.predict_proba(df.drop(columns="loan_status"))[:, 1]
    # Form kutularının izin verdiği aralıkta olan (ve eksik değeri olmayan) satırlar
    uygun = d[d.person_age.between(18, 80) & d.person_income.between(4000, 1_000_000)
              & d.person_emp_length.between(0, 40) & d.loan_amnt.between(500, 35000)
              & d.loan_int_rate.between(5, 24) & d.cb_person_cred_hist_length.between(2, 30)]
    makul = (uygun.cb_person_default_on_file == "N") & (uygun.person_emp_length <= uygun.person_age - 18)   # çalışma süresi yaşla çelişmesin
    kosullar = [
        ("Kredi çıkar  1", 0, uygun.risk < 0.10),
        ("Kredi çıkar  2", 0, (uygun.risk < 0.10) & (uygun.loan_grade == "D") & (uygun.person_home_ownership == "OWN")
                                   & (uygun.person_income >= 90000) & (uygun.person_age >= 28) & makul),
        ("Kredi çıkmaz  1", 1, uygun.risk > 0.90),
        ("Kredi çıkmaz  2", 1, (uygun.risk > 0.90) & uygun.loan_grade.isin(["A", "B", "C"])
                                    & (uygun.loan_percent_income >= 0.40) & makul),
    ]
    ornekler = {}
    for ad, durum, maske in kosullar:
        aday = uygun[(uygun.loan_status == durum) & maske]
        if len(aday) > 0:
            ornekler[ad] = {"form": forma_cevir(aday.sample(1, random_state=1).iloc[0]), "gercek": durum}
    return ornekler


@st.cache_resource
def yukle():
    # Eğitilmiş modeli, veriyi, "ortalama başvuran" değerlerini ve hazır örnekleri bir kez yükler
    model, df = model_yukle()
    return model, df, referans_degerler(df), ornekleri_bul(model, df)


model, df, referans, ORNEKLER = yukle()
st.session_state["_ornekler"] = ORNEKLER      # seçim kutusunun callback'i buradan okur

# Form alanlarının ilk değerleri (yalnızca ilk açılışta): ilk hazır örnek ("Kredi çıkar  1") ile açılır
ILK_FORM = next(iter(ORNEKLER.values()))["form"] if ORNEKLER else VARSAYILAN
for k, v in ILK_FORM.items():
    st.session_state.setdefault(k, v)


def ornek_uygula():
    """Hazır örnek seçilince form alanlarını örneğin değerleriyle doldurur."""
    sec = st.session_state["ornek_sec"]
    if sec is None:
        return
    for k, v in st.session_state["_ornekler"][sec]["form"].items():
        st.session_state[k] = v


def ne_degismeli(model, bv, esik):
    """Reddedilen başvuruda, diğer bilgiler sabitken TEK bir bilgiyi değiştirerek krediyi onaya çeviren en küçük değişikliği arar."""
    def riskler(degisimler):
        satirlar = []
        for d in degisimler:
            r = {**bv, **d}
            r["loan_percent_income"] = round(r["loan_amnt"] / r["person_income"], 2)    # kredi/gelir oranı yeniden hesaplanır
            satirlar.append(r)
        return model.predict_proba(pd.DataFrame(satirlar))[:, 1]

    def ilk_onay(adaylar):
        """Adaylar değişikliğin küçüğünden büyüğüne sıralı; riski eşiğin altına inen ilk adayı döndürür."""
        if not adaylar:
            return None
        for aday, risk in zip(adaylar, riskler(adaylar)):
            if risk < esik:
                return aday
        return None

    oneriler = []
    a = ilk_onay([{"loan_amnt": t} for t in range(int(bv["loan_amnt"]) - 500, 499, -500)])
    if a:
        oneriler.append(f"Kredi tutarı ${sayi(a['loan_amnt'])} olsaydı (şu an ${sayi(int(bv['loan_amnt']))})")
    a = ilk_onay([{"loan_int_rate": round(bv["loan_int_rate"] - 0.1 * i, 1)}
                  for i in range(1, int(round((bv["loan_int_rate"] - 5.0) * 10)) + 1)])
    if a:
        oneriler.append(f"Faiz oranı %{a['loan_int_rate']:.1f} olsaydı (şu an %{bv['loan_int_rate']:.1f})")
    harfler = list("ABCDEFG")
    a = ilk_onay([{"loan_grade": g} for g in reversed(harfler[:harfler.index(bv["loan_grade"])])])
    if a:
        oneriler.append(f"Kredi derecesi {a['loan_grade']} olsaydı (şu an {bv['loan_grade']})")
    gelir_ust = min(1_000_000, int(bv["person_income"]) * 3)
    a = ilk_onay([{"person_income": g} for g in range(int(bv["person_income"]) + 1000, gelir_ust + 1, 1000)])
    if a:
        oneriler.append(f"Yıllık gelir ${sayi(a['person_income'])} olsaydı (şu an ${sayi(int(bv['person_income']))})")
    return oneriler


@st.cache_data
def test_tahminleri(_model, _df):
    """02_model.py ile aynı bölmeyle (test_size=0.2, stratify, random_state=42) test setindeki gerçek etiketleri ve model olasılıklarını verir."""
    X, y = _df.drop(columns="loan_status"), _df["loan_status"]
    _, X_te, _, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    return y_te.values, _model.predict_proba(X_te)[:, 1]


@st.cache_data
def esik_tablosu(y, p):
    """Ret eşiği 0.05'ten 0.95'e giderken precision, recall, F1 ile kaçırılan kötü kredi ve yanlış ret sayıları."""
    es = np.round(np.arange(0.05, 0.951, 0.01), 2)
    tahmin = p[None, :] >= es[:, None]               # satır: eşik, sütun: başvuru (True = reddedildi)
    kotu = y == 1
    tp = (tahmin & kotu).sum(axis=1)                 # doğru yakalanan temerrüt
    fp = (tahmin & ~kotu).sum(axis=1)                # yanlışlıkla reddedilen iyi müşteri
    fn = (~tahmin & kotu).sum(axis=1)                # kaçırılan kötü kredi
    pre = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    rec = tp / kotu.sum()
    f1 = np.where(pre + rec > 0, 2 * pre * rec / np.maximum(pre + rec, 1e-12), 0.0)
    return pd.DataFrame({"Eşik": es, "Precision": pre, "Recall": rec, "F1": f1, "Kaçırılan": fn, "Yanlış ret": fp})


st.title("Kredi başvuru değerlendirme")
tab1, tab2, tab3 = st.tabs(["Karar", "Model sonuçları", "Veri"])

# ---------------- Karar sekmesi ----------------
with tab1:
    b1, b2 = st.tabs(["Başvuru", "Maliyet simülasyonu"])

    with b1:
        # ---------------- Ana sayfa: kullanıcının gireceği bilgiler ----------------
        st.header("Başvuru bilgileri")
        st.radio("Hazır örnek", list(ORNEKLER), index=0, horizontal=True, key="ornek_sec", on_change=ornek_uygula)

        with st.container(border=True):
            c1, c2, c3 = st.columns(3)

            # 1. sütun: kişisel bilgiler
            yas = c1.slider("Yaş", 18, 80, key="f_yas")
            gelir = c1.number_input("Yıllık gelir ($)", 4000, 1_000_000, step=1000, key="f_gelir")
            ev = c1.selectbox("Ev durumu", ["RENT", "MORTGAGE", "OWN", "OTHER"], key="f_ev",
                              format_func=lambda x: {"RENT": "Kiracı", "MORTGAGE": "İpotekli", "OWN": "Ev sahibi", "OTHER": "Diğer"}[x])
            calisma = c1.slider("Çalışma süresi (yıl)", 0, 40, key="f_calisma")

            # 2. sütun: kredi bilgileri
            amac = c2.selectbox("Kredi amacı", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
                                key="f_amac",
                                format_func=lambda x: {"EDUCATION": "Eğitim", "MEDICAL": "Sağlık", "VENTURE": "Girişim", "PERSONAL": "Kişisel",
                                                       "DEBTCONSOLIDATION": "Borç birleştirme", "HOMEIMPROVEMENT": "Ev yenileme"}[x])
            derece = c2.selectbox("Kredi derecesi (A en iyi, G en kötü)", list("ABCDEFG"), key="f_derece")
            tutar = c2.number_input("Kredi tutarı ($)", 500, 35000, step=500, key="f_tutar")
            faiz = c2.slider("Faiz oranı (%)", 5.0, 24.0, step=0.1, key="f_faiz")

            # 3. sütun: kredi geçmişi ve karar eşiği
            gecmis_temerrut = c3.selectbox("Geçmişte ödenmeyen kredisi var mı?", ["N", "Y"], key="f_gecmis",
                                           format_func=lambda x: "Evet" if x == "Y" else "Hayır")
            kredi_gecmisi = c3.slider("Kredi geçmişi (yıl)", 2, 30, key="f_kredi_gecmisi")
            esik = c3.slider("Ret eşiği", 0.10, 0.90, 0.50, 0.05,
                             help="Temerrüt olasılığı bu değerin üstündeyse kredi verilmez. Eşik düşerse model daha temkinli olur: "
                                  "daha çok kötü krediyi yakalar (recall artar) ama daha çok iyi müşteriyi de reddeder (precision düşer).")

        # Modelin beklediği sütun adlarıyla bir başvuru kaydı oluştur
        basvuru = {
            "person_age": yas, "person_income": gelir, "person_home_ownership": ev, "person_emp_length": float(calisma),
            "loan_intent": amac, "loan_grade": derece, "loan_amnt": tutar, "loan_int_rate": float(faiz),
            "loan_percent_income": round(tutar / gelir, 2),   # kredi tutarının gelire oranı, otomatik hesaplanır
            "cb_person_default_on_file": gecmis_temerrut, "cb_person_cred_hist_length": kredi_gecmisi,
        }

        # Test et butonu: tıklanınca o anki bilgiler ve eşik kaydedilir, karar bu kayda göre gösterilir
        if st.button("Test et", type="primary", use_container_width=True):
            st.session_state["sonuc"] = {"basvuru": dict(basvuru), "esik": esik}

        if "sonuc" in st.session_state:
            bv = st.session_state["sonuc"]["basvuru"]     # butona basıldığı andaki başvuru
            es = st.session_state["sonuc"]["esik"]        # butona basıldığı andaki ret eşiği
            if bv != basvuru or es != esik:
                st.caption("Bilgiler değişti. Güncel sonuç için tekrar «Test et» butonuna basın.")

            risk = tahmin_et(model, bv)        # modelin verdiği temerrüt olasılığı (0 ile 1 arası)
            if risk >= es:
                st.error("KREDİ ÇIKMAZ: bu başvuru reddedilir.")
            else:
                st.success("KREDİ ÇIKAR: bu başvuru onaylanır.")

            a, b = st.columns(2)
            a.metric("Temerrüt olasılığı", f"%{risk * 100:.1f}")
            b.metric("Kredi tutarı / gelir", f"%{bv['loan_percent_income'] * 100:.0f}")
            st.progress(min(max(risk, 0.0), 1.0))

            if risk >= es:
                st.subheader("Kredi çıkması için ne değişmeli?")
                oneriler = ne_degismeli(model, bv, es)
                if oneriler:
                    st.info("Diğer bilgiler aynı kalıp **yalnızca biri** değişseydi kredi çıkardı:\n\n"
                            + "\n".join(f"- {o}" for o in oneriler)
                            + "\n\n**Çıkarım:** Başvuranın doğrudan değiştirebildiği tek bilgi kredi tutarıdır. "
                              "Derece ve faiz oranını banka belirler, gelir ise kısa sürede değişmez. "
                              "Her öneri modelin hesabıdır, bankanın gerçek kararı olmak zorunda değildir.")
                else:
                    st.info("Tek bir bilgiyi değiştirmek bu başvuruyu onaya çevirmeye yetmiyor. "
                            "Kredi tutarı, faiz ve derece gibi birkaç bilginin birlikte iyileşmesi gerekir.")

            ac = aciklama_hesapla(model, bv, referans)
            ac["Yön"] = ac["Etki"].apply(lambda v: "Riski artırıyor" if v > 0 else "Riski azaltıyor")
            fig = px.bar(ac, x="Etki", y="Öznitelik", orientation="h", color="Yön",
                         color_discrete_map={"Riski artırıyor": "#a33b3b", "Riski azaltıyor": "#3b5b8a"})
            fig.update_layout(height=360, xaxis_title="Risk olasılığına katkı", yaxis_title="", legend_title_text="",
                              margin=dict(t=10, b=10), plot_bgcolor="white")
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)
            st.info("**Çıkarım:** Kırmızı çubuklar bu başvuruda riski artıran, mavi çubuklar riski azaltan bilgilerdir. "
                    "Çubuğun uzunluğu, o bilginin riski ortalama başvurana göre ne kadar değiştirdiğini gösterir. "
                    "Tüm etkilerin toplamı, bu başvurunun riski ile ortalama başvuranın riski arasındaki farka eşittir.")

    with b2:
        st.write("Hata türlerinin bedelini girin, her ret eşiğinde test setindeki toplam maliyeti görün. "
                 "Bu bölüm örnek bir senaryodur: tutarlar varsayımdır, gerçek banka verisi değildir.")
        k1, k2 = st.columns(2)
        kayip = k1.number_input("Kaçırılan her kötü kredinin maliyeti ($)", 500, 50000, 5000, 500, key="m_kotu",
                                help="Temerrüde düşen ve model tarafından onaylanan bir kredinin bankaya ortalama zararı.")
        kacan = k2.number_input("Reddedilen her iyi müşterinin kaybı ($)", 100, 20000, 1000, 100, key="m_iyi",
                                help="Ödeyecek olan bir müşteri yanlışlıkla reddedilince kaçan ortalama kâr.")
        t = esik_tablosu(*test_tahminleri(model, df)).copy()
        t["Maliyet"] = t["Kaçırılan"] * kayip + t["Yanlış ret"] * kacan
        en = t.loc[t["Maliyet"].idxmin()]
        var = t[t["Eşik"] == 0.5].iloc[0]
        tasarruf = var["Maliyet"] - en["Maliyet"]

        s1, s2, s3 = st.columns(3)
        s1.metric("0.50 eşiğinde maliyet", f"${sayi(int(var['Maliyet']))}")
        s2.metric(f"En düşük maliyet (eşik {en['Eşik']:.2f})", f"${sayi(int(en['Maliyet']))}")
        s3.metric("Tasarruf", f"${sayi(int(tasarruf))}", help="0.50 eşiğine göre, en uygun eşikte azalan toplam maliyet")

        fig = px.line(t, x="Eşik", y="Maliyet", custom_data=["Kaçırılan", "Yanlış ret"], color_discrete_sequence=["#1f3a5f"])
        fig.update_traces(line=dict(width=2.5),
                          hovertemplate="Eşik: %{x:.2f}<br>Toplam maliyet: $%{y:,.0f}<br>"
                                        "Kaçırılan kötü kredi: %{customdata[0]}<br>Yanlışlıkla reddedilen: %{customdata[1]}<extra></extra>")
        fig.add_trace(go.Scatter(x=[en["Eşik"]], y=[en["Maliyet"]], mode="markers", showlegend=False,
                                 marker=dict(size=11, color="#a33b3b", line=dict(width=2, color="white")),
                                 hovertemplate="En düşük maliyet: $%{y:,.0f}<extra></extra>"))
        fig.add_vline(x=0.5, line_dash="dot", line_color="#8a94a6", annotation_text="Varsayılan 0.50", annotation_position="top right")
        fig.update_layout(height=400, xaxis_title="Ret eşiği", yaxis_title="Toplam maliyet ($)",
                          plot_bgcolor="white", margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)

        if en["Eşik"] < 0.5:
            yon = (f"Kaçırılan bir kötü kredi, reddedilen bir iyi müşteriden {kayip / kacan:.1f} kat pahalı olduğu için en uygun eşik 0.50'nin altına iniyor: "
                   "model daha çok müşteri reddediyor ama daha az kötü kredi kaçırıyor.")
        elif en["Eşik"] > 0.5:
            yon = ("İyi müşteri kaybı bu varsayımda görece pahalı olduğu için en uygun eşik 0.50'nin üstüne çıkıyor: "
                   "model daha az müşteri reddediyor.")
        else:
            yon = "Bu varsayımlarda iki hata türünün dengesi 0.50 eşiğini en uygun yapıyor."
        st.info(f"**Çıkarım:** Bu varsayımlarla toplam maliyet eşik {en['Eşik']:.2f} civarında en düşük (${sayi(int(en['Maliyet']))}); "
                f"varsayılan 0.50 eşiği ${sayi(int(var['Maliyet']))} tutuyor. " + yon + " "
                "Yani doğru eşik yalnızca modelin başarısına değil, iki hatanın bedeline de bağlı.")

# ---------------- Model sonuçları ----------------
with tab2:
    try:
        m1, m2, m3, m4 = st.tabs(["Model karşılaştırması", "Tahmin sonuçları", "Öznitelik önemi", "Eşik analizi"])

        with m1:
            te = pd.read_csv("sonuc_test.csv", index_col=0)
            uz = te[["accuracy", "precision", "recall", "f1", "roc_auc"]].reset_index().melt(
                id_vars="Model", var_name="Metrik", value_name="Değer")
            uz["Metrik"] = uz["Metrik"].map({"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
                                             "f1": "F1", "roc_auc": "ROC-AUC"})
            fig = px.bar(uz, x="Model", y="Değer", color="Metrik", barmode="group",
                         color_discrete_sequence=["#c6dbef", "#9ecae1", "#6baed6", "#3182bd", "#08519c"])
            fig.update_traces(hovertemplate="%{x}<br>%{fullData.name}: %{y:.3f}<extra></extra>")
            fig.update_layout(height=400, yaxis_range=[0, 1], xaxis_title="", yaxis_title="", legend_title_text="",
                              plot_bgcolor="white", margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)
            st.info("**Çıkarım:** Gradient Boosting test setinde en yüksek F1 (0.842) ve ROC-AUC (0.948) değerine ulaştığı için nihai model seçildi. "
                    "Lojistik Regresyon en yüksek recall'a (0.779) sahip ama precision'ı düşük (0.566), yani çok sayıda iyi müşteriyi de reddediyor. "
                    "Random Forest sonuçları yakın olsa da eğitim F1'i yaklaşık 0.995 olduğu için belirgin aşırı öğreniyor.")

        with m2:
            etiket = ["Ödedi", "Temerrüt"]
            oran = [[v / sum(satir) * 100 for v in satir] for satir in CONFUSION]     # her gerçek sınıfın içindeki yüzde
            fig = go.Figure(go.Heatmap(
                z=CONFUSION, x=etiket, y=etiket, customdata=oran, colorscale="Blues", showscale=False,
                xgap=2, ygap=2, texttemplate="%{z}", textfont=dict(size=22),
                hovertemplate="Gerçek: %{y}<br>Tahmin: %{x}<br>Kişi sayısı: %{z}<br>"
                              "Gerçek %{y} olanların oranı: %{customdata:.1f}%<extra></extra>"))
            fig.update_layout(height=420, xaxis_title="Tahmin", yaxis_title="Gerçek", yaxis_autorange="reversed",
                              plot_bgcolor="white", margin=dict(t=10, b=10))
            sol, sag = st.columns([3, 2])
            sol.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)
            with sag:
                a1, a2 = st.columns(2)
                a1.metric("Yakalanan temerrüt", sayi(CONFUSION[1][1]), help="Gerçekten temerrüde düşen ve modelin reddettiği başvurular")
                a2.metric("Kaçırılan temerrüt", sayi(CONFUSION[1][0]), help="Temerrüde düşen ama modelin onayladığı başvurular")
                a1.metric("Doğru onaylanan", sayi(CONFUSION[0][0]), help="Ödeyen ve modelin onayladığı başvurular")
                a2.metric("Yanlış reddedilen", sayi(CONFUSION[0][1]), help="Ödeyecek olan ama modelin reddettiği başvurular")
                st.info("**Çıkarım:** Test setinde 1.418 temerrüt vakasının 1.047'si yakalandı (recall yaklaşık %74), 371'i kaçırıldı. "
                        "Buna karşılık ödeyecek 5.062 kişiden yalnızca 21'i yanlışlıkla reddedildi (precision yaklaşık %98). "
                        "Kaçırılan kötü krediler asıl risk olduğu için ret eşiği düşürülerek recall artırılabilir.")

        with m3:
            imp = pd.DataFrame({"Öznitelik": [OZNITELIK_ADLARI.get(k, k) for k in ONEM],
                                "Önem": list(ONEM.values())}).sort_values("Önem")
            fig = px.bar(imp, x="Önem", y="Öznitelik", orientation="h", color_discrete_sequence=["#1f3a5f"])
            fig.update_traces(hovertemplate="%{y}<br>F1 düşüşü: %{x:.3f}<extra></extra>")
            fig.update_layout(height=420, xaxis_title="Önem (bilgi karıştırılınca F1'deki düşüş)", yaxis_title="",
                              plot_bgcolor="white", margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)
            st.info("**Çıkarım:** Modelin kararını en çok kredi/gelir oranı etkiliyor, ardından ev durumu, kredi amacı ve kredi derecesi geliyor. "
                    "Kredi geçmişi uzunluğu ve geçmiş temerrüt kaydı neredeyse hiç etki etmiyor. "
                    "Ev durumunun bu kadar önemli olması dolaylı ayrımcılık riski taşıyor.")

        with m4:
            t = esik_tablosu(*test_tahminleri(model, df))
            uz = t.melt(id_vars="Eşik", value_vars=["Precision", "Recall", "F1"], var_name="Metrik", value_name="Değer")
            fig = px.line(uz, x="Eşik", y="Değer", color="Metrik",
                          color_discrete_map={"Precision": "#9ecae1", "Recall": "#a33b3b", "F1": "#1f3a5f"})
            fig.update_traces(hovertemplate="%{fullData.name}: %{y:.3f}<extra></extra>", line=dict(width=2.5))
            en = t.loc[t["F1"].idxmax()]
            fig.add_trace(go.Scatter(x=[en["Eşik"]], y=[en["F1"]], mode="markers", showlegend=False,
                                     marker=dict(size=11, color="#1f3a5f", line=dict(width=2, color="white")),
                                     hovertemplate="En yüksek F1: %{y:.3f}<extra></extra>"))
            fig.add_vline(x=0.5, line_dash="dot", line_color="#8a94a6", annotation_text="Varsayılan 0.50", annotation_position="bottom right")
            fig.update_xaxes(hoverformat=".2f")
            fig.update_layout(height=420, hovermode="x unified", yaxis_range=[0, 1.02], xaxis_title="Ret eşiği",
                              yaxis_title="", legend_title_text="", plot_bgcolor="white", margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)
            st.info("**Çıkarım:** Eşik düştükçe model daha temkinli oluyor: 0.10'da temerrütlerin %91'i yakalanıyor (recall) ama reddedilenlerin yalnızca %53'ü gerçekten kötü (precision). "
                    "F1, 0.30 ile 0.60 arasında neredeyse sabit (0.835 - 0.846) ve en yüksek değerine 0.44 civarında ulaşıyor, yani varsayılan 0.50 iyi bir seçim. "
                    "Eşiği bu aralığın dışına çekmek, hangi hatanın bizim için daha pahalı olduğuna bağlı bir iş kararıdır.")
    except FileNotFoundError:
        st.info("Sonuç dosyaları bulunamadı. Önce 02_model.py çalıştırılmalı.")

# ---------------- Demografik analiz yardımcıları ----------------
DEMOGRAFIK_ETKENLER = ["person_age", "person_income", "person_emp_length", "person_home_ownership"]
GRUP_ADLARI = {
    "RENT": "Kiracı", "MORTGAGE": "İpotekli", "OWN": "Ev sahibi", "OTHER": "Diğer",
    "EDUCATION": "Eğitim", "MEDICAL": "Sağlık", "VENTURE": "Girişim", "PERSONAL": "Kişisel",
    "DEBTCONSOLIDATION": "Borç birleştirme", "HOMEIMPROVEMENT": "Ev yenileme", "Y": "Evet", "N": "Hayır",
}


def _say(x):
    """Tam sayıysa 36.000, değilse 10,5 gibi yazar."""
    x = float(x)
    return sayi(int(x)) if x.is_integer() else f"{x:.2f}".rstrip("0").rstrip(".").replace(".", ",")


@st.cache_data
def etken_siralamasi(_df):
    """Her etken için en riskli ve en az riskli grup arasındaki temerrüt oranı farkını (yüzde puan) hesaplar.
    Sayısal etkenler 5 eşit büyüklükte gruba bölünür, kategorik olanlar kendi kategorileriyle kalır.
    Başvuruların %0.5'inden az olan gruplar (ör. 'Diğer' ev durumu) sıralamayı bozmasın diye sayılmaz."""
    satirlar = []
    for c, ad in OZNITELIK_ADLARI.items():
        s = _df[c]
        if pd.api.types.is_numeric_dtype(s):
            g = pd.qcut(s.rank(method="first"), 5, labels=False)
            aralik = s.groupby(g).agg(["min", "max"])
            isim = {k: f"{_say(r['min'])} - {_say(r['max'])}" for k, r in aralik.iterrows()}
        else:
            g = s
            isim = {k: GRUP_ADLARI.get(k, k) for k in s.dropna().unique()}
        t = _df.groupby(g).loan_status.agg(["mean", "size"])
        t = t[t["size"] >= 0.005 * len(_df)]
        en_kotu, en_iyi = t["mean"].idxmax(), t["mean"].idxmin()
        satirlar.append({
            "Etken": ad,
            "Fark": (t["mean"].max() - t["mean"].min()) * 100,
            "Tür": "Demografik" if c in DEMOGRAFIK_ETKENLER else "Kredi ile ilgili",
            "Açıklama": f"En riskli grup: {isim[en_kotu]} (%{t['mean'].max() * 100:.1f})<br>"
                        f"En az riskli grup: {isim[en_iyi]} (%{t['mean'].min() * 100:.1f})",
        })
    return pd.DataFrame(satirlar).sort_values("Fark")


@st.cache_data
def demografik_tablolar(_df):
    """Yaş, gelir, çalışma süresi ve ev durumuna göre temerrüt oranı tabloları (Grup, Oran %, Kişi)."""
    def tablo(grup):
        t = _df.groupby(grup, observed=True).loan_status.agg(["mean", "size"])
        return pd.DataFrame({"Grup": t.index.astype(str), "Oran": t["mean"].values * 100,
                             "Kişi": [sayi(int(n)) for n in t["size"]]})

    yas = pd.cut(_df.person_age, [17, 22, 25, 30, 35, 45, 80],
                 labels=["18-22", "23-25", "26-30", "31-35", "36-45", "46+"])
    gelir = pd.cut(_df.person_income, [0, 30000, 45000, 60000, 80000, 120000, 1_000_000],
                   labels=["≤30 bin", "30-45 bin", "45-60 bin", "60-80 bin", "80-120 bin", "120 bin+"])
    calisma = pd.cut(_df.person_emp_length, [-1, 0, 2, 5, 10, 60],        # eksik değerler gruba dahil edilmez
                     labels=["0 yıl", "1-2 yıl", "3-5 yıl", "6-10 yıl", "11+ yıl"])
    ev = pd.Categorical(_df.person_home_ownership.map(GRUP_ADLARI),
                        categories=["Ev sahibi", "İpotekli", "Kiracı", "Diğer"], ordered=True)
    return {"yas": tablo(yas), "gelir": tablo(gelir), "calisma": tablo(calisma), "ev": tablo(pd.Series(ev, index=_df.index))}


@st.cache_data
def amac_tablosu(_df):
    """Kredi amacına göre temerrüt oranı (düşükten yükseğe), Grup / Oran % / Kişi."""
    t = _df.groupby("loan_intent").loan_status.agg(["mean", "size"]).sort_values("mean")
    return pd.DataFrame({"Grup": [GRUP_ADLARI.get(k, k) for k in t.index], "Oran": t["mean"].values * 100,
                         "Kişi": [sayi(int(n)) for n in t["size"]]})


def grup_grafigi(t, baslik, ort):
    """Gruplara göre temerrüt oranı çubuk grafiği. Kesikli çizgi: genel ortalama. Hepsi aynı ölçekte (0-50)."""
    fig = px.bar(t, x="Grup", y="Oran", custom_data=["Kişi"], color_discrete_sequence=["#1f3a5f"], title=baslik)
    fig.update_traces(hovertemplate="%{x}<br>Temerrüt oranı: %{y:.1f}%<br>Başvuru sayısı: %{customdata[0]}<extra></extra>")
    fig.add_hline(y=ort, line_dash="dot", line_color="#8a94a6")
    fig.update_layout(height=340, yaxis_range=[0, 50], xaxis_title="", yaxis_title="Temerrüt oranı (%)",
                      plot_bgcolor="white", margin=dict(t=50, b=10))
    return fig


# ---------------- Veri ----------------
with tab3:
    v1, v2, v3 = st.tabs(["Veri seti", "Demografik analiz", "Kredi amacı"])

    with v1:
        st.subheader("Veri seti")
        ham = ham_satir_sayisi()
        n = len(df)
        n_test = math.ceil(0.2 * n)        # 02_model.py'deki test_size=0.2 ile aynı
        n_egitim = n - n_test
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Toplam veri", sayi(ham), help="credit_risk_dataset.csv dosyasındaki ham başvuru sayısı")
        k2.metric("Temizlik sonrası", sayi(n),
                  help=f"{sayi(ham - n)} satır silindi: tekrar eden kayıtlar ve aykırı değerler (yaş > 80, çalışma süresi > 60 yıl, gelir > 1 milyon)")
        k3.metric("Eğitim seti (%80)", sayi(n_egitim))
        k4.metric("Test seti (%20)", sayi(n_test))
        k5.metric("Temerrüt oranı", f"%{df.loan_status.mean() * 100:.1f}", help="Eğitim ve test setinde de yaklaşık aynı")
        st.caption("Veri, temerrüt oranı korunarak %80 eğitim ve %20 test olarak ayrıldı (stratified, random_state=42). "
                   "Hiperparametre ayarı eğitim setinde 5 katlı çapraz doğrulamayla yapıldı.")
        o1 = df.groupby("loan_grade").loan_status.mean().mul(100).reset_index()
        st.plotly_chart(px.bar(o1, x="loan_grade", y="loan_status", title="Kredi derecesine göre temerrüt oranı (%)",
                               labels={"loan_status": "%", "loan_grade": "Derece"}, color_discrete_sequence=["#1f3a5f"]),
                        use_container_width=True, config=PLOTLY_AYAR)
        st.info("**Çıkarım:** Temerrüt oranı kredi derecesiyle birlikte artıyor: A'da %10, C'de %21 iken D'de %59'a, G'de %98'e çıkıyor. "
                "En büyük sıçrama C ile D arasında yaşanıyor. "
                "Bu yüzden kredi derecesi modelin en güçlü sinyallerinden biri.")

    with v2:
        ort = df.loan_status.mean() * 100

        st.subheader("Hangi etken kredinin çıkıp çıkmamasını en çok etkiliyor?")
        st.write("Her etken için en riskli grup ile en az riskli grup arasındaki temerrüt oranı farkı gösteriliyor. "
                 "Fark büyüdükçe o etken, kredinin ödenip ödenmeyeceğini daha çok ayırıyor.")
        sira = etken_siralamasi(df)
        fig = px.bar(sira, x="Fark", y="Etken", color="Tür", orientation="h", custom_data=["Açıklama"],
                     color_discrete_map={"Demografik": "#1f3a5f", "Kredi ile ilgili": "#a9b8cc"},
                     category_orders={"Etken": list(sira["Etken"]), "Tür": ["Demografik", "Kredi ile ilgili"]})
        fig.update_traces(hovertemplate="<b>%{y}</b><br>Gruplar arası fark: %{x:.1f} puan<br>%{customdata[0]}<extra></extra>")
        fig.update_layout(height=450, xaxis_title="Temerrüt oranı farkı (yüzde puan)", yaxis_title="", legend_title_text="",
                          legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                          plot_bgcolor="white", margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True, config=PLOTLY_AYAR)
        st.info("**Çıkarım:** Temerrüt oranını en çok ayıran etkenler kredi derecesi, faiz oranı ve kredi/gelir oranı. "
                "Demografik etkenler içinde yıllık gelir ilk sırada, ardından ev durumu ve çalışma süresi geliyor; yaş neredeyse hiç ayırt edici değil. "
                "Bu sıralama yalnızca verideki oranlara dayanıyor ve etkenler birbiriyle ilişkili olduğu için model sonuçlarındaki sıralamayla birebir aynı çıkmaz.")

        st.subheader("Demografik gruplara göre temerrüt oranı")
        st.caption(f"Kesikli çizgi genel ortalamayı (%{ort:.1f}) gösterir. Dört grafik de aynı ölçekte (0-50) çizildi, "
                   "böylece çubukların eğimine bakarak hangi etkenin daha belirleyici olduğu karşılaştırılabilir.")
        tb = demografik_tablolar(df)

        d1, d2 = st.columns(2)
        d1.plotly_chart(grup_grafigi(tb["yas"], "Yaş grubuna göre temerrüt oranı (%)", ort),
                        use_container_width=True, config=PLOTLY_AYAR)
        d1.info("**Çıkarım:** 18-22 yaş grubunda oran %25.9 ile en yüksek, 23 yaş ve üstünde ise %20 ile %22.5 arasında neredeyse sabit kalıyor. "
                "Yaşın tek başına etkisi küçük. 46 yaş üstü grup yalnızca 641 başvuru içerdiği için dikkatli yorumlanmalı.")
        d2.plotly_chart(grup_grafigi(tb["gelir"], "Yıllık gelire göre temerrüt oranı (%)", ort),
                        use_container_width=True, config=PLOTLY_AYAR)
        d2.info("**Çıkarım:** Gelir arttıkça temerrüt oranı düzenli azalıyor: 30 bin dolar ve altında %45.6 iken 80 bin dolar üstünde yaklaşık %9.5. "
                "Demografik etkenler içinde en güçlü ayrımı gelir yapıyor. "
                "80 bin dolardan sonra düşüş duruyor, yani daha fazla gelir riski artık azaltmıyor.")

        d3, d4 = st.columns(2)
        d3.plotly_chart(grup_grafigi(tb["calisma"], "Çalışma süresine göre temerrüt oranı (%)", ort),
                        use_container_width=True, config=PLOTLY_AYAR)
        d3.info("**Çıkarım:** Çalışma süresi uzadıkça oran azalıyor: hiç çalışmamışlarda %28.0, 11 yıl ve üzerinde çalışanlarda %16.2. "
                "Etkisi gelirden daha zayıf, çünkü iki uçtaki fark yaklaşık 12 puan.")
        d4.plotly_chart(grup_grafigi(tb["ev"], "Ev durumuna göre temerrüt oranı (%)", ort),
                        use_container_width=True, config=PLOTLY_AYAR)
        d4.info("**Çıkarım:** Kiracıların temerrüt oranı %31.6 iken ev sahiplerinde %7.5, ipotekli olanlarda %12.6. "
                "Bu fark gelirden sonra en güçlü demografik ayrım, ama ev durumu gelirle ilişkili olduğu için dolaylı ayrımcılık riski taşıyor. "
                "'Diğer' grubu yalnızca 106 başvuru içerdiği için güvenilir bir yorum yapılamaz.")

    with v3:
        st.subheader("Kredi amacına göre temerrüt oranı")
        ort = df.loan_status.mean() * 100
        st.caption(f"Kesikli çizgi genel ortalamayı (%{ort:.1f}) gösterir. Kredi amacı demografik değil, kredi ile ilgili bir etkendir.")
        st.plotly_chart(grup_grafigi(amac_tablosu(df), "Kredi amacına göre temerrüt oranı (%)", ort),
                        use_container_width=True, config=PLOTLY_AYAR)
        st.info("**Çıkarım:** Girişim (%14.9) ve eğitim (%17.3) kredileri ortalamanın altında kalırken borç birleştirme (%28.7), sağlık (%26.8) ve ev yenileme (%26.2) belirgin biçimde riskli. "
                "En riskli ile en az riskli amaç arasında yaklaşık 14 puan fark var; bu fark kredi derecesindeki (yaklaşık 61 puan) ve faiz oranındaki (yaklaşık 42 puan) farkın çok altında. "
                "Veri, bu farkın nedenini tek başına göstermez; amaç, kredi derecesi ve gelirle ilişkili olabilir.")