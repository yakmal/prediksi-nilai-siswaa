# Prediksi Nilai Akhir Siswa

Aplikasi Streamlit untuk memperkirakan nilai akhir (G3, skala 0-20) mata pelajaran Bahasa Portugis.

## Halaman
Beranda, Prediksi siswa, Prediksi massal (CSV), Simulasi, Riwayat, Tentang model.

## Cara menjalankan
Gunakan Python 3.12.

    pip install -r requirements.txt
    streamlit run app.py

## Keterangan model
- Pipeline: StandardScaler + RandomForestRegressor (300 pohon, min_samples_leaf=2)
- Atribut: age, studytime, failures, absences, G1, G2
- Evaluasi: MAE 0.724, MSE 1.442, RMSE 1.201, R² 0.852
