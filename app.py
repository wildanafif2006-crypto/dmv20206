
import streamlit as st, pandas as pd, numpy as np, joblib, matplotlib.pyplot as plt

st.set_page_config(page_title="Segmentasi Nasabah Kartu Kredit", layout="wide")
A = joblib.load("model.joblib")
F = A["features"]

def predict(d):
    d = d[F].copy().astype(float)
    d[A["freq_cols"]] = d[A["freq_cols"]].clip(0, 1)
    d[A["log_cols"]] = np.log1p(d[A["log_cols"]].clip(lower=0))
    Z = A["scaler"].transform(d)
    lab = A["kmeans"].predict(Z)
    return lab, A["pca2"].transform(Z)

st.title("Segmentasi Nasabah Kartu Kredit (K-Means)")
tab1, tab2, tab3 = st.tabs(["Prediksi satu nasabah", "Prediksi batch (CSV)", "Profil segmen"])

with tab1:
    st.write("Isi perilaku penggunaan kartu nasabah (nilai awal = median populasi).")
    cols = st.columns(3); vals = {}
    for i, f in enumerate(F):
        lo, hi = float(A["q05"][f]), float(A["q95"][f]); med = float(A["medians"][f])
        top = 1.0 if f in A["freq_cols"] or f == "PRC_FULL_PAYMENT" else max(hi * 3, med * 2, 1.0)
        vals[f] = cols[i % 3].number_input(f, min_value=0.0, max_value=float(top) if top <= 1 else None, value=med)
    if st.button("Prediksi segmen", type="primary"):
        lab, p = predict(pd.DataFrame([vals]))
        st.success(A["names"][int(lab[0])])
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(A["X2"][:, 0], A["X2"][:, 1], c=A["labels2"], cmap="tab10", s=5, alpha=.4)
        ax.scatter(p[:, 0], p[:, 1], c="red", marker="*", s=300, edgecolor="k", label="Nasabah ini")
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend(); st.pyplot(fig)

with tab2:
    st.write("Unggah CSV dengan kolom: " + ", ".join(F))
    up = st.file_uploader("File CSV", type="csv")
    if up:
        d = pd.read_csv(up); miss = [c for c in F if c not in d.columns]
        if miss: st.error(f"Kolom hilang: {miss}")
        else:
            d[F] = d[F].fillna(pd.Series(A["medians"]))
            lab, _ = predict(d); d["Cluster"] = lab; d["Segmen"] = d["Cluster"].map(A["names"])
            st.dataframe(d.head(50)); st.bar_chart(d["Segmen"].value_counts())
            st.download_button("Unduh hasil", d.to_csv(index=False).encode(), "hasil_segmentasi.csv")

with tab3:
    st.write(f"Jumlah segmen: {A['k']}")
    st.dataframe(A["profile"])
    for k, v in A["names"].items(): st.markdown(f"- **{v}**")
