import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# =====================================================
# MEMBACA DATASET
# =====================================================
df = pd.read_csv(
    "Klasifikasi Tingkat Kemiskinan di Indonesia.csv",
    sep=";"
)

# =====================================================
# KONVERSI DATA NUMERIK
# =====================================================
kolom_numerik = [
    "Tingkat Pengangguran Terbuka",
    "Umur Harapan Hidup (Tahun)",
    "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)",
    "Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)"
]

for kolom in kolom_numerik:
    df[kolom] = (
        df[kolom]
        .astype(str)
        .str.replace(",", ".", regex=False)
    )

    df[kolom] = pd.to_numeric(
        df[kolom],
        errors="coerce"
    )

# =====================================================
# PARAMETER (X)
# =====================================================
X = df[
    [
        "Tingkat Pengangguran Terbuka",
        "Umur Harapan Hidup (Tahun)",
        "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)"
    ]
]

# =====================================================
# TARGET (Y)
# =====================================================
y = df[
    "Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)"
]

# =====================================================
# HAPUS DATA KOSONG
# =====================================================
data = pd.concat([X, y], axis=1)
data = data.dropna()

X = data[X.columns]
y = data[y.name]

# =====================================================
# SPLIT DATA
# =====================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =====================================================
# MODEL REGRESI
# =====================================================
model = LinearRegression()

model.fit(X_train, y_train)

# =====================================================
# PREDIKSI
# =====================================================
y_pred = model.predict(X_test)

# =====================================================
# EVALUASI
# =====================================================
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("=" * 60)
print("       REGRESI LINEAR BERGANDA")
print("=" * 60)

print(f"Jumlah Data : {len(data)}")
print(f"R² Score    : {r2:.4f}")
print(f"MAE         : {mae:.4f}")

print("\nPersamaan Regresi:")

print(
    f"Y = {model.intercept_:.4f}"
    f" + ({model.coef_[0]:.4f} × Tingkat Pengangguran)"
    f" + ({model.coef_[1]:.4f} × Umur Harapan Hidup)"
    f" + ({model.coef_[2]:.8f} × Pengeluaran per Kapita)"
)

# =====================================================
# CONTOH PREDIKSI
# =====================================================
contoh = pd.DataFrame({
    "Tingkat Pengangguran Terbuka": [5],
    "Umur Harapan Hidup (Tahun)": [72],
    "Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)": [12000]
})

hasil = model.predict(contoh)

print("\nPrediksi Persentase Penduduk Miskin")
print(f"Hasil Prediksi : {hasil[0]:.2f}%")

# =====================================================
# GRAFIK 1
# AKTUAL VS PREDIKSI
# =====================================================
plt.figure(figsize=(8,6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())

plt.plot(
    [min_val, max_val],
    [min_val, max_val],
    '--',
    linewidth=2,
    label="Prediksi Ideal"
)

plt.title(
    f"Aktual vs Prediksi Kemiskinan\nR² = {r2:.4f}"
)

plt.xlabel("Kemiskinan Aktual (%)")
plt.ylabel("Kemiskinan Prediksi (%)")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

# =====================================================
# GRAFIK 2
# PENGARUH MASING-MASING PARAMETER
# =====================================================
plt.figure(figsize=(8,5))

parameter = [
    "Pengangguran",
    "Umur Harapan Hidup",
    "Pengeluaran per Kapita"
]

plt.bar(
    parameter,
    model.coef_
)

plt.title("Pengaruh Parameter terhadap Kemiskinan")
plt.ylabel("Nilai Koefisien")

plt.grid(axis="y")

plt.tight_layout()
plt.show()

# =====================================================
# GRAFIK 3
# PENGANGGURAN VS KEMISKINAN
# =====================================================
plt.figure(figsize=(8,5))

plt.scatter(
    data["Tingkat Pengangguran Terbuka"],
    data["Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)"]
)

plt.title("Tingkat Pengangguran vs Kemiskinan")

plt.xlabel("Tingkat Pengangguran Terbuka")
plt.ylabel("Persentase Kemiskinan")

plt.grid(True)

plt.tight_layout()
plt.show()

# =====================================================
# GRAFIK 4
# UHH VS KEMISKINAN
# =====================================================
plt.figure(figsize=(8,5))

plt.scatter(
    data["Umur Harapan Hidup (Tahun)"],
    data["Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)"]
)

plt.title("Umur Harapan Hidup vs Kemiskinan")

plt.xlabel("Umur Harapan Hidup (Tahun)")
plt.ylabel("Persentase Kemiskinan")

plt.grid(True)

plt.tight_layout()
plt.show()

# =====================================================
# GRAFIK 5
# PENGELUARAN VS KEMISKINAN
# =====================================================
plt.figure(figsize=(8,5))

plt.scatter(
    data["Pengeluaran per Kapita Disesuaikan (Ribu Rupiah/Orang/Tahun)"],
    data["Persentase Penduduk Miskin (P0) Menurut Kabupaten/Kota (Persen)"]
)

plt.title("Pengeluaran per Kapita vs Kemiskinan")

plt.xlabel("Pengeluaran per Kapita")
plt.ylabel("Persentase Kemiskinan")

plt.grid(True)

plt.tight_layout()
plt.show()