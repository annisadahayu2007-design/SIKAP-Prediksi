import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="SIKAP",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 SIKAP")
st.subheader("Sistem Prediksi Kelulusan Akademik Mahasiswa")

st.sidebar.header("Input Data Mahasiswa")

nama = st.sidebar.text_input("Nama Mahasiswa")
nim = st.sidebar.text_input("NIM")

ipk = st.sidebar.slider("IPK", 0.00, 4.00, 3.00)
kehadiran = st.sidebar.slider("Kehadiran (%)", 0, 100, 80)
sks = st.sidebar.slider("SKS Lulus", 0, 160, 120)

status_sp = st.sidebar.checkbox("Mengikuti Semester Pendek")

st.divider()

col1, col2 = st.columns(2)

# =========================
# LOGIKA
# =========================
with col1:
    st.header("1. Logika")

    x = ipk >= 2.75
    y = sks >= 144
    z = status_sp

    logika = (x and y) or z

    st.write("x = IPK ≥ 2.75 :", x)
    st.write("y = SKS ≥ 144 :", y)
    st.write("z = Semester Pendek :", z)

    st.latex(r"L=(x \land y)\lor z")

    if logika:
        st.success("Lulus Berdasarkan Logika")
    else:
        st.error("Tidak Lulus Berdasarkan Logika")

# =========================
# HIMPUNAN
# =========================
with col2:
    st.header("2. Himpunan")

    A = ipk >= 3.00
    B = kehadiran >= 80
    C = sks >= 100

    st.write("A = IPK ≥ 3.00 =", A)
    st.write("B = Kehadiran ≥ 80 =", B)
    st.write("C = SKS ≥ 100 =", C)

    if A and B and C:
        st.success("Mahasiswa termasuk A ∩ B ∩ C")
    else:
        st.warning("Belum masuk himpunan lulus tepat waktu")

st.divider()

col3, col4 = st.columns(2)

# =========================
# BOOLEAN
# =========================
with col3:
    st.header("3. Boolean")

    p = ipk >= 3.00
    q = kehadiran >= 80
    r = sks >= 144

    perhatian = (not p) or (not r)

    st.write("p =", p)
    st.write("q =", q)
    st.write("r =", r)

    if perhatian:
        st.warning("Perlu Perhatian Akademik")
    else:
        st.success("Kondisi Akademik Baik")

# =========================
# SPL DAN DETERMINAN
# =========================
with col4:
    st.header("4. SPL dan Determinan")

    A = np.array([
        [0.4, 0.8, 0.9],
        [0.3, 0.6, 0.5],
        [0.2, 0.4, 0.3]
    ])

    b = np.array([85, 60, 40])

    det = np.linalg.det(A)

    st.write("Determinan =", round(det, 6))

    if abs(det) > 0.0001:
        bobot = np.linalg.solve(A, b)

        st.success("Solusi Unik")

        st.write("Bobot:")
        st.write("IPK =", round(bobot[0], 3))
        st.write("Kehadiran =", round(bobot[1], 3))
        st.write("SKS =", round(bobot[2], 3))
    else:
        st.error("Tidak memiliki solusi unik")

st.divider()

# =========================
# MATRIKS
# =========================

st.header("5. Matriks")

data = np.array([[ipk, kehadiran, sks]])

df = pd.DataFrame(
    data,
    columns=["IPK", "Kehadiran", "SKS"]
)

st.dataframe(df)

st.divider()

# =========================
# VEKTOR
# =========================

st.header("6. Vektor dan Cosine Similarity")

profil_mhs = np.array([
    ipk,
    kehadiran / 100,
    sks / 144
])

profil_ideal = np.array([
    3.75,
    0.90,
    1.00
])

dot = np.dot(profil_mhs, profil_ideal)

sim = dot / (
    np.linalg.norm(profil_mhs)
    * np.linalg.norm(profil_ideal)
)

st.metric(
    "Cosine Similarity",
    f"{sim:.4f}"
)

if sim >= 0.95:
    st.success("Profil Sangat Mirip Lulusan Terbaik")
elif sim >= 0.75:
    st.warning("Butuh Peningkatan")
else:
    st.error("Perlu Bimbingan Akademik")

st.divider()

# =========================
# SKOR AKHIR
# =========================

st.header("Hasil Prediksi")

skor = (
    (ipk / 4) * 35 +
    (kehadiran / 100) * 40 +
    (sks / 144) * 25
)

st.metric(
    "Skor Prediksi",
    f"{skor:.2f}"
)

if skor >= 75:
    st.success("Prediksi: LULUS TEPAT WAKTU")
elif skor >= 60:
    st.warning("Prediksi: BERPOTENSI LULUS")
else:
    st.error("Prediksi: BERISIKO")

# =========================
# GRAFIK
# =========================

st.header("Visualisasi")

fig, ax = plt.subplots()

ax.scatter(ipk, sks)

ax.set_xlabel("IPK")
ax.set_ylabel("SKS")
ax.set_title("Grafik IPK vs SKS")

st.pyplot(fig)