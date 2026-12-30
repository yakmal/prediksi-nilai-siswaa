import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).parent
MODEL_NAME = "model_regresi_student.pkl"
# kolom: (label, min, maks, bawaan)
FIELDS = {
    "age": ("Usia (tahun)", 15, 22, 17),
    "studytime": ("Waktu belajar (1 sampai 4)", 1, 4, 2),
    "failures": ("Kegagalan kelas sebelumnya", 0, 3, 0),
    "absences": ("Jumlah ketidakhadiran", 0, 93, 4),
    "G1": ("Nilai periode 1 (G1)", 0, 20, 11),
    "G2": ("Nilai periode 2 (G2)", 0, 20, 11),
}
STUDY = {1: "Kurang dari 2 jam", 2: "2 sampai 5 jam", 3: "5 sampai 10 jam", 4: "Lebih dari 10 jam"}

st.set_page_config(page_title="Rapor Cerdas", page_icon="🎓", layout="wide")
st.markdown("""<style>
.kop{background:#123B4A;color:#fff;border-radius:14px;padding:28px 32px;margin-bottom:24px;border-bottom:6px solid #F2B134}
.kop h1{color:#fff;margin:0;padding:0;font-size:2rem}
.kop p{margin:8px 0 0;max-width:60ch}
.nilai{border:2px solid #123B4A;border-radius:14px;padding:20px;text-align:center;background:#fff;color:#123B4A}
.nilai b{display:block;font-size:4rem;line-height:1.1}
</style>""", unsafe_allow_html=True)


def header(title, text):
    st.markdown(f'<div class="kop"><h1>{title}</h1><p>{text}</p></div>', unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(BASE / MODEL_NAME)


try:
    model = load_model()
except FileNotFoundError:
    st.error(f"File {MODEL_NAME} tidak ditemukan. Letakkan satu folder dengan app.py.")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat. Periksa versi library di requirements.txt. Detail: {e}")
    st.stop()

history = st.session_state.setdefault("riwayat", [])


def predict(df):
    return model.predict(df[list(model.feature_names_in_)])


def inputs(prefix):
    values = {}
    cols = st.columns(2)
    for i, (key, (label, lo, hi, default)) in enumerate(FIELDS.items()):
        with cols[i % 2]:
            if key == "studytime":
                values[key] = st.selectbox("Waktu belajar per minggu", list(STUDY), index=1,
                                           format_func=STUDY.get, key=prefix + key)
            elif key == "failures":
                values[key] = st.selectbox(label, [0, 1, 2, 3], key=prefix + key,
                                           format_func=lambda x: "3 atau lebih" if x == 3 else str(x))
            else:
                values[key] = st.slider(label, lo, hi, default, key=prefix + key)
    return values


def home():
    header("Rapor Cerdas", "Perkirakan nilai akhir Bahasa Portugis siswa sebelum ujian akhir tiba.")
    features = [
        ("Prediksi siswa", "Isi data satu siswa dan lihat perkiraan nilai G3."),
        ("Prediksi massal", "Unggah CSV untuk satu kelas, lalu unduh hasilnya."),
        ("Simulasi", "Lihat perubahan prediksi jika satu data siswa diubah."),
        ("Riwayat", "Bandingkan prediksi yang sudah dibuat selama sesi ini."),
        ("Tentang model", "Algoritma, metrik evaluasi, dan atribut terpenting."),
    ]
    for col, (title, text) in zip(st.columns(5), features):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.write(text)
    st.info("Pilih halaman lewat menu di samping.")


def single():
    header("Prediksi siswa", "Isi data siswa, lalu tekan tombol prediksi.")
    left, right = st.columns([2, 1], gap="large")
    with left:
        name = st.text_input("Nama siswa (opsional)", max_chars=50)
        values = inputs("p_")
        clicked = st.button("Prediksi nilai", type="primary")
    with right:
        if not clicked:
            st.info("Hasil prediksi akan muncul di sini.")
            return
        try:
            result = float(predict(pd.DataFrame([values]))[0])
        except Exception as e:
            st.error(f"Prediksi gagal. Periksa input lalu coba lagi. Detail: {e}")
            return
        st.markdown(f'<div class="nilai">Prediksi G3<b>{result:.2f}</b>dari 20</div>', unsafe_allow_html=True)
        if result >= 10:
            st.success("Di atas batas lulus (10).")
        else:
            st.error("Di bawah batas lulus (10). Siswa ini perlu pendampingan.")
        if values["G1"] == 0 or values["G2"] == 0:
            st.warning("G1 atau G2 bernilai 0. Pastikan itu bukan data kosong.")
        history.append({"Nama": name.strip() or "Tanpa nama", **values, "Prediksi G3": round(result, 2)})


def batch():
    header("Prediksi massal", "Unggah data satu kelas dalam format CSV.")
    template = pd.DataFrame([{k: v[3] for k, v in FIELDS.items()}])
    st.download_button("Unduh contoh CSV", template.to_csv(index=False), "contoh.csv", "text/csv")
    file = st.file_uploader("File CSV", type="csv")
    if file is None:
        return
    try:
        df = pd.read_csv(file, sep=None, engine="python")
        missing = [k for k in FIELDS if k not in df.columns]
        if missing:
            st.error(f"Kolom belum ada: {', '.join(missing)}. Ikuti contoh CSV.")
            return
        data = df[list(FIELDS)].apply(pd.to_numeric, errors="coerce")
        valid = pd.Series(True, index=df.index)
        for key, (_, lo, hi, _) in FIELDS.items():
            valid &= data[key].between(lo, hi)
        if df.empty or not valid.all():
            rows = ", ".join(str(i + 1) for i in df.index[~valid][:10])
            st.error(f"Data kosong atau di luar rentang. Periksa baris data: {rows or '-'}.")
            return
        df["Prediksi G3"] = predict(data).round(2)
        df["Status"] = df["Prediksi G3"].map(lambda x: "Lulus" if x >= 10 else "Perlu pendampingan")
    except Exception as e:
        st.error(f"File tidak bisa diproses. Pastikan formatnya CSV. Detail: {e}")
        return
    a, b, c = st.columns(3)
    a.metric("Jumlah siswa", len(df))
    b.metric("Rata-rata prediksi", f"{df['Prediksi G3'].mean():.2f}")
    c.metric("Perlu pendampingan", int((df["Prediksi G3"] < 10).sum()))
    st.dataframe(df, hide_index=True)
    st.download_button("Unduh hasil", df.to_csv(index=False), "hasil_prediksi.csv", "text/csv")


def simulate():
    header("Simulasi", "Ubah satu atribut dan lihat reaksi model, sementara data lain tetap.")
    values = inputs("s_")
    key = st.selectbox("Atribut yang diuji", list(FIELDS), index=5, format_func=lambda k: FIELDS[k][0])
    _, lo, hi, _ = FIELDS[key]
    df = pd.DataFrame([{**values, key: x} for x in range(lo, hi + 1)])
    df["Prediksi G3"] = predict(df)
    st.line_chart(df, x=key, y="Prediksi G3", x_label=FIELDS[key][0])
    st.caption("Grafik menunjukkan perilaku model, bukan bukti sebab akibat.")


def show_history():
    header("Riwayat", "Prediksi yang dibuat selama sesi ini. Data hilang jika halaman dimuat ulang.")
    if not history:
        st.info("Belum ada riwayat. Buat prediksi di halaman Prediksi siswa.")
        return
    df = pd.DataFrame(history)
    st.dataframe(df, hide_index=True)
    st.download_button("Unduh riwayat", df.to_csv(index=False), "riwayat.csv", "text/csv")
    if st.button("Hapus riwayat"):
        history.clear()
        st.rerun()


def about():
    header("Tentang model", "Random Forest Regressor (300 pohon) dengan StandardScaler, dataset Student Performance (Bahasa Portugis).")
    try:
        m = json.loads((BASE / "metrics.json").read_text())
        for col, key in zip(st.columns(4), ["MAE", "MSE", "RMSE", "R2"]):
            col.metric("R²" if key == "R2" else key, f"{m[key]:.3f}")
    except (OSError, ValueError, KeyError):
        st.info("Metrik tidak tersedia. Periksa file metrics.json.")
    st.subheader("Pengaruh tiap atribut")
    st.bar_chart(pd.DataFrame({"Tingkat kepentingan": model[-1].feature_importances_},
                              index=model.feature_names_in_))


st.navigation([
    st.Page(home, title="Beranda", icon="🏠", default=True),
    st.Page(single, title="Prediksi siswa", icon="🎯"),
    st.Page(batch, title="Prediksi massal", icon="📄"),
    st.Page(simulate, title="Simulasi", icon="📈"),
    st.Page(show_history, title="Riwayat", icon="🕘"),
    st.Page(about, title="Tentang model", icon="ℹ️"),
]).run()
