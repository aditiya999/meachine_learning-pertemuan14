import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Klasifikasi Jenis Wine", page_icon="🍷", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.joblib")
KELAS = {0: "Kultivar 1 (class_0)", 1: "Kultivar 2 (class_1)", 2: "Kultivar 3 (class_2)"}


# ----------------------------------------------------------------- Data
@st.cache_data
def load_data():
    X, y = load_wine(return_X_y=True, as_frame=True)
    return X, y


X, y = load_data()
FEATURES = list(X.columns)


# ----------------------------------------------------------------- Model
@st.cache_resource
def load_model():
    """Muat model.joblib. Jika gagal (mis. beda versi library), latih ulang otomatis."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1, max_iter=3000, random_state=42)),
        ])
        model.fit(X, y)
        return model


model = load_model()

# Hasil eksperimen (dari proses training): test set 20%, setelah tuning, rata-rata makro
HASIL = pd.DataFrame(
    {
        "accuracy": [0.9722, 1.0, 1.0],
        "precision": [0.9778, 1.0, 1.0],
        "recall": [0.9667, 1.0, 1.0],
        "f1": [0.9710, 1.0, 1.0],
    },
    index=["Logistic Regression", "KNN", "Random Forest"],
)
CV = pd.DataFrame(
    {
        "F1 CV sebelum tuning": [0.9796, 0.9512, 0.9789],
        "F1 CV sesudah tuning": [0.9796, 0.9579, 0.9789],
        "Parameter terbaik": [
            "C=1",
            "n_neighbors=7, weights=uniform",
            "n_estimators=100, max_depth=None, min_samples_split=2",
        ],
    },
    index=["Logistic Regression", "KNN", "Random Forest"],
)

# ----------------------------------------------------------------- UI
st.title("🍷 Klasifikasi Jenis Wine")
st.caption("Mini Project Machine Learning · Dataset: Wine (UCI) · Model: Logistic Regression")
st.info("Aplikasi ini dibuat untuk keperluan pembelajaran.")

tab_pred, tab_model, tab_about = st.tabs(["🔮 Prediksi", "📊 Performa Model", "ℹ️ Tentang"])

with tab_pred:
    st.subheader("Masukkan hasil analisis kimia wine")
    st.write("Geser slider atau ketik nilainya. Nilai awal adalah rata-rata dataset.")

    values = {}
    cols = st.columns(3)
    for i, feat in enumerate(FEATURES):
        lo, hi, mean = float(X[feat].min()), float(X[feat].max()), float(X[feat].mean())
        pad = (hi - lo) * 0.1
        with cols[i % 3]:
            values[feat] = st.slider(
                feat.replace("_", " ").capitalize(),
                min_value=max(0.0, lo - pad),
                max_value=hi + pad,
                value=mean,
                key=feat,
            )

    if st.button("Prediksi", type="primary", width="stretch"):
        X_new = pd.DataFrame([values])[FEATURES]
        pred = int(model.predict(X_new)[0])
        proba = model.predict_proba(X_new)[0]

        st.divider()
        st.success(f"### Prediksi: {KELAS[pred]}  ·  probabilitas {proba[pred]:.1%}")

        c1, c2, c3 = st.columns(3)
        for c, k in zip((c1, c2, c3), range(3)):
            c.metric(KELAS[k], f"{proba[k]:.1%}")
        st.bar_chart(pd.Series(proba, index=[KELAS[k] for k in range(3)]))

with tab_model:
    st.subheader("Perbandingan Model (setelah tuning, pada test set)")
    st.dataframe(HASIL.style.format("{:.4f}").highlight_max(axis=0, color="#cfe8cf"), width="stretch")
    st.bar_chart(HASIL)

    st.subheader("Dampak Hyperparameter Tuning (GridSearchCV, 5-fold)")
    st.dataframe(CV, width="stretch")
    st.caption(
        "Model dipilih berdasarkan F1 cross-validation (bukan test set). "
        "Test set hanya 36 sampel, sehingga selisih satu prediksi sudah mengubah skor cukup besar."
    )

    st.subheader("Pengaruh Fitur (rata-rata |koefisien| Logistic Regression)")
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        imp = pd.Series(np.abs(clf.coef_).mean(axis=0), index=FEATURES).sort_values()
        st.bar_chart(imp, horizontal=True)
    elif hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=FEATURES).sort_values()
        st.bar_chart(imp, horizontal=True)

with tab_about:
    st.markdown(
        """
**Dataset.** Wine (UCI, via scikit-learn): 178 sampel, 13 fitur hasil analisis kimia,
3 kelas kultivar wine dari wilayah yang sama di Italia.

**Metode.** `StandardScaler` dan model dibungkus dalam `Pipeline`. Tiga model dibandingkan
(Logistic Regression, KNN, Random Forest). Tuning memakai `GridSearchCV` dengan
`StratifiedKFold` 5-fold dan metrik F1 makro. Model terbaik dipilih berdasarkan F1
cross-validation, lalu dievaluasi pada test set 20%.
"""
    )
