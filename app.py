import streamlit as st
import tensorflow as tf
import numpy as np
import json
import joblib
from PIL import Image
from pathlib import Path

# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="ChiliScan - Identifikasi Penyakit Daun Cabai",
    page_icon="🌶️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "Model_Cabai"

MODEL_PATH = MODEL_DIR / "model_mobilenetv2_final.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"

OCSVM_PATH = MODEL_DIR / "ocsvm_model.pkl"
SCALER_PATH = MODEL_DIR / "ocsvm_scaler.pkl"

# =====================================================
# 2. CSS / DESAIN WEBSITE
# =====================================================

st.markdown("""
<style>

/* Pengaturan umum */
#MainMenu, footer, header {
    visibility: hidden;
}

.stApp {
    background:
        linear-gradient(
            110deg,
            rgba(0,45,17,0.88),
            rgba(12,75,25,0.78)
        ),
        url("https://asset.kompas.com/crops/RKafkbNgY5qg9Q7NW9SvWPKNNV0=/100x67:900x600/1200x800/data/photo/2022/02/18/620f859c6820a.jpg");

    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

.block-container {
    max-width: 100%;
    width: 100%;
    padding-top: 2rem;
    padding-bottom: 2rem;
    padding-left: 3%;
    padding-right: 3%;
}

/* Navigasi */
.navbar {
    background: rgba(0, 55, 22, 0.95);
    padding: 17px 25px;
    border-radius: 15px;
    margin-bottom: 35px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    color: white;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}

.brand {
    font-size: 27px;
    font-weight: 800;
    color: white;
    letter-spacing: 1px;
}

.brand span {
    color: #ff3737;
}

.brand-subtitle {
    font-size: 20px;
    font-weight: 600;
    color: #e5eee5;
    margin-top: 7px;
    letter-spacing: 0.5px;
}

.nav-menu {
    font-size: 15px;
    font-weight: 600;
    color: white;
    word-spacing: 12px;
}

.ai-badge {
    background: rgba(160, 220, 35, 0.15);
    color: #d5ff60;
    padding: 10px 20px;
    border-radius: 30px;
    font-weight: 700;
}

/* Judul halaman */
.hero-label {
    display: inline-block;
    background: rgba(120, 190, 75, 0.22);
    color: #d9f5a0;
    padding: 10px 18px;
    border-radius: 30px;
    font-size: 14px;
    margin-bottom: 15px;
}

.hero-title {
    color: white;
    font-size: 43px;
    line-height: 1.25;
    font-weight: 800;
    margin-bottom: 20px;
}

.hero-title span {
    color: #9ee85a;
}

.hero-description {
    color: #f0f5ed;
    font-size: 17px;
    line-height: 1.7;
    max-width: 550px;
}

/* Kartu fitur */
.feature-card {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 15px;
    padding: 18px 12px;
    color: white;
    min-height: 100px;
}

.feature-title {
    font-size: 16px;
    font-weight: 700;
    color: #eaffd9;
}

.feature-description {
    font-size: 12px;
    color: #e5eee5;
}

/* Panel upload */
.upload-card {
    background: white;
    padding: 25px 25px 10px 25px;
    border-radius: 18px 18px 0 0;
    box-shadow: 0 10px 30px rgba(0,0,0,0.2);
}

.upload-heading {
    color: #202b24;
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 8px;
}

.upload-subtitle {
    color: #6b746e;
    font-size: 14px;
    margin-bottom: 15px;
}

/* Area uploader */
[data-testid="stFileUploader"] {
    background: white;
    border: none;
    border-radius: 0;
    padding: 0 25px 15px 25px;
    margin-top: -1px;
}

/* Tombol */
.stButton > button {
    background: #07863e;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    width: 100%;
    min-height: 48px;
}

.stButton > button:hover {
    background: #056b31;
    color: white;
    border: none;
}

.upload-info {
    background: #eff9f1;
    border: 1px solid #d5edda;
    padding: 15px;
    border-radius: 0 0 18px 18px;
    color: #315d3d;
    font-size: 13px;
    margin-top: -1px;
}
/* Panel upload utama */
.st-key-upload_panel {
    background-color: #ffffff;
    padding: 25px;
    border-radius: 18px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.10);
    border: 1px solid #d5edda;
}

/* Tombol */
.stButton > button {
    background: #07863e;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px;
    font-weight: 700;
    width: 100%;
    min-height: 48px;
}

.stButton > button:hover {
    background: #056b31;
    color: white;
    border: none;
}

/* Area uploader */
[data-testid="stFileUploader"] {
    background: #f8fbf8;
    border: 2px dashed #83c997;
    border-radius: 12px;
    padding: 15px;
}

/* Bagian bawah */
.section-heading {
    color: #173c24;
    text-align: center;
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-line {
    width: 85px;
    height: 4px;
    background: #07863e;
    border-radius: 5px;
    margin: 10px auto 25px auto;
}

.white-section {
    background: #ffffff;
    padding: 25px;
    border-radius: 16px;
    color: #24352a;
    margin-top: 30px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.12);
}

.result-title {
    color: #145c2d;
    font-size: 21px;
    font-weight: 800;
}

.result-class {
    background: #e9f8ec;
    color: #087b37;
    padding: 10px 15px;
    border-radius: 10px;
    display: inline-block;
    font-size: 18px;
    font-weight: 800;
}

.confidence {
    color: #07863e;
    font-size: 30px;
    font-weight: 800;
}

.category-item {
    background: #f3f8f3;
    border-radius: 10px;
    padding: 12px;
    margin-bottom: 10px;
    color: #25452e;
    font-size: 14px;
    font-weight: 600;
}

.footer {
    background: #003b19;
    color: white;
    padding: 20px;
    margin-top: 30px;
    border-radius: 12px;
    text-align: center;
    font-size: 13px;
}

/* Tampilan layar kecil */
@media (max-width: 768px) {
    .hero-title {
        font-size: 32px;
    }

    .navbar {
        flex-direction: column;
        gap: 12px;
        text-align: center;
    }

    .nav-menu {
        word-spacing: 5px;
        font-size: 12px;
    }
}


/* MEMPERBESAR TAMPILAN UTAMA CHILISCAN */

.hero-title {
    font-size: 60px;
    line-height: 1.3;
}

.hero-description {
    font-size: 21px;
    line-height: 1.8;
    max-width: 750px;
}

.brand {
    font-size: 36px;
}

.brand-subtitle {
    font-size: 14px;
}

.nav-menu {
    font-size: 19px;
}

.ai-badge {
    font-size: 16px;
    padding: 12px 24px;
}

.upload-heading {
    font-size: 32px;
}

.upload-subtitle {
    font-size: 17px;
}

.feature-card {
    min-height: 140px;
    padding: 25px;
}

.feature-title {
    font-size: 19px;
}

.feature-description {
    font-size: 15px;
}

.section-heading {
    font-size: 36px;
}

.result-title {
    font-size: 26px;
}

.category-item {
    font-size: 17px;
    padding: 16px;
}


/* =========================================
   PEMBESARAN KESELURUHAN WEBSITE CHILISCAN
========================================= */

/* Navbar */
.navbar {
    padding: 28px 40px;
    min-height: 100px;
    border-radius: 18px;
    margin-bottom: 45px;
}

.brand {
    font-size: 52px;
    font-weight: 900;
}

.brand-subtitle {
    font-size: 21px;
    margin-top: 8px;
}

.nav-menu {
    font-size: 20px;
    word-spacing: 14px;
}

.ai-badge {
    font-size: 18px;
    padding: 14px 26px;
}

/* Judul utama */
.hero-title {
    font-size: 68px;
    line-height: 1.25;
    margin-bottom: 25px;
}

.hero-label {
    font-size: 17px;
    padding: 13px 22px;
}

.hero-description {
    font-size: 23px;
    line-height: 1.8;
    max-width: 750px;
}

/* Panel upload */
.upload-card {
    padding: 40px;
}

.upload-heading {
    font-size: 34px;
}

.upload-subtitle {
    font-size: 19px;
}

[data-testid="stFileUploader"] {
    padding: 22px;
}

.upload-info {
    font-size: 17px;
    padding: 20px;
}

/* Kartu fitur */
.feature-card {
    min-height: 160px;
    padding: 28px 22px;
    border-radius: 18px;
}

.feature-title {
    font-size: 21px;
}

.feature-description {
    font-size: 17px;
}

/* Bagian hasil klasifikasi */
.white-section {
    padding: 38px;
    border-radius: 20px;
    margin-top: 35px;
}

.section-heading {
    font-size: 40px;
}

.result-title {
    font-size: 30px;
}

.result-class {
    font-size: 23px;
    padding: 14px 20px;
}

.confidence {
    font-size: 40px;
}

/* Informasi enam kelas */
.category-item {
    font-size: 18px;
    padding: 20px;
    border-radius: 14px;
}


/* MEMPERBESAR PANEL UNGGAH GAMBAR */

.st-key-upload_panel {
    padding: 40px !important;
    min-height: 430px;
    border-radius: 22px;
}

/* Judul unggah gambar */
.st-key-upload_panel h3 {
    font-size: 34px !important;
    font-weight: 800;
    margin-bottom: 18px;
}

/* Tulisan petunjuk upload */
.st-key-upload_panel p {
    font-size: 20px !important;
    line-height: 1.6;
}

/* Area pemilihan gambar */
.st-key-upload_panel [data-testid="stFileUploader"] {
    padding: 28px !important;
    min-height: 150px;
    border: 2px dashed #83c997;
    border-radius: 16px;
}

/* Tulisan di dalam uploader */
.st-key-upload_panel [data-testid="stFileUploader"] section {
    font-size: 18px;
}

/* Tombol klasifikasi */
.st-key-upload_panel .stButton > button {
    min-height: 65px;
    font-size: 21px;
    font-weight: 800;
    border-radius: 13px;
    margin-top: 15px;
}

/* Kotak pemberitahuan */
.st-key-upload_panel [data-testid="stAlert"] {
    font-size: 17px;
    padding: 20px;
    margin-top: 20px;
}

/* MENU NAVIGASI */
.nav-menu {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 45px;
    padding-left: 35px;
    padding-right: 35px;
}

.nav-menu a {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 23px;
    font-weight: 800;
    color: #ffffff !important;
    text-decoration: none !important;
    cursor: pointer;
    white-space: nowrap;
    transition: 0.3s;
}

.nav-menu a span {
    font-size: 25px;
}

.nav-menu a:hover {
    color: #d5f5dc !important;
    transform: translateY(-2px);
}

/* MEMPERBESAR TULISAN KARTU FITUR */
.feature-card {
    min-height: 190px;
    padding: 35px 28px;
}

.feature-title {
    font-size: 28px !important;
    font-weight: 800;
    margin-bottom: 15px;
}

.feature-description {
    font-size: 21px !important;
    line-height: 1.6;
    font-weight: 500;
}

/* JUDUL 6 KATEGORI: PUTIH */
.section-heading.judul-enam-kategori {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

/* JUDUL HASIL KLASIFIKASI: HIJAU TUA */
.section-heading.judul-hasil {
    color: #173c24 !important;
    -webkit-text-fill-color: #173c24 !important;
}

.rejection-box {
    background-color: #ffffff !important;
    color: #222222 !important;
    padding: 25px;
    border-radius: 15px;
    margin-top: 15px;
    border: 1px solid #dddddd;
    font-size: 19px;
    line-height: 1.7;
}

.rejection-box h3,
.rejection-box h4,
.rejection-box p {
    color: #222222 !important;
}

.rejection-box h3 {
    font-size: 24px;
    font-weight: 800;
}

.rejection-box h4 {
    font-size: 21px;
    font-weight: 800;
}

.rejection-detail {
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT MODEL DAN NAMA KELAS
# =====================================================

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data
def load_classes():
    with open(CLASS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

# Memuat model MobileNetV2 dan nama kelas
try:
    model = load_model()
    class_names = load_classes()

except Exception as e:
    st.error(f"Gagal memuat model atau daftar kelas: {e}")
    st.stop()



# =====================================================
# 4. MEMUAT MODEL OCSVM DAN STANDARDSCALER
# =====================================================

@st.cache_resource
def load_ocsvm():
    return joblib.load(OCSVM_PATH)

@st.cache_resource
def load_scaler():
    return joblib.load(SCALER_PATH)

try:
    ocsvm = load_ocsvm()
    scaler = load_scaler()

    feature_extractor = tf.keras.Model(
        inputs=model.input,
        outputs=model.get_layer("global_average_pooling2d").output
    )

except Exception as e:
    st.error(f"Gagal memuat komponen penyaringan gambar: {e}")
    st.stop()



# =====================================================
# 5. INFORMASI ENAM KATEGORI
# =====================================================

class_information = {
    "Bacterial_Spot": {
        "name": "Bercak Bakteri",
        "description": "Kondisi daun yang menunjukkan gejala bercak akibat infeksi bakteri."
    },
    "Cercospora_Leaf_Spot": {
        "name": "Bercak Daun Cercospora",
        "description": "Penyakit daun yang ditandai dengan munculnya bercak pada permukaan daun."
    },
    "Curl_Virus": {
        "name": "Virus Keriting Daun",
        "description": "Kondisi daun yang mengalami gejala keriting akibat infeksi virus."
    },
    "Healthy_Leaf": {
        "name": "Daun Sehat",
        "description": "Daun cabai yang termasuk dalam kategori sehat."
    },
    "Nutrition_Deficiency": {
        "name": "Kekurangan Nutrisi",
        "description": "Kondisi daun yang menunjukkan gejala kekurangan unsur hara."
    },
    "Powdery_Mildew": {
        "name": "Embun Tepung",
        "description": "Penyakit yang ditandai dengan munculnya lapisan menyerupai tepung pada daun."
    }
}


# =====================================================
# 6. NAVIGASI WEBSITE
# =====================================================

st.html("""
<div class="navbar">

    <div>
        <div class="brand">🌶️ <span>Chili</span>Scan</div>

        <div class="brand-subtitle">
            Sistem Identifikasi Penyakit Daun Cabai
        </div>
    </div>

    <div class="nav-menu">
        <a href="#beranda">
        <span>🏠</span> Beranda
        </a>

        <a href="#klasifikasi">
        <span>🔍</span> Klasifikasi
        </a>

        <a href="#informasi">
        <span>ⓘ</span> Informasi
        </a>

        <a href="#tentang">
        <span>👤</span> Tentang
        </a>
    </div>

    <div class="ai-badge">
        ✨ AI Powered
    </div>

</div>
""")

st.html("""
<h1 style="color:white;">
    TES TAMPILAN CHILISCAN
</h1>
""")



# =====================================================
# 7. BAGIAN UTAMA / BERANDA
# =====================================================

st.html('<div id="beranda"></div>')

left, right = st.columns([1.2, 1], gap="large")

with left:

    st.html("""
    <div style="padding: 25px 10px 10px 10px;">

        <div class="hero-label">
            🌿 Teknologi AI untuk Pertanian
        </div>

        <div class="hero-title">
            Kenali Penyakit<br>
            <span>Daun Cabai</span>
        </div>

        <div class="hero-description">
            ChiliScan menggunakan kecerdasan buatan
            MobileNetV2 untuk mengidentifikasi penyakit
            atau kondisi pada daun cabai dengan cepat
            dan mudah.
        </div>

    </div>
    """)

    st.write("")

    f1, f2, f3 = st.columns(3)

    with f1:
        st.markdown("""
        <div class="feature-card">
            🎯 <span class="feature-title">Akurat</span>
            <div class="feature-description">
                Model AI MobileNetV2
            </div>
        </div>
        """, unsafe_allow_html=True)

    with f2:
        st.markdown("""
        <div class="feature-card">
            🌿 <span class="feature-title">6 Kelas</span>
            <div class="feature-description">
                Klasifikasi penyakit dan kondisi
            </div>
        </div>
        """, unsafe_allow_html=True)

    with f3:
        st.markdown("""
        <div class="feature-card">
            ⚡ <span class="feature-title">Cepat</span>
            <div class="feature-description">
                Hasil prediksi dalam hitungan detik
            </div>
        </div>
        """, unsafe_allow_html=True)




# =====================================================
# 8. FUNGSI PENYARINGAN GAMBAR MENGGUNAKAN OCSVM
# =====================================================

def screening_gambar(image_array):

    # 1. Ekstraksi fitur menggunakan MobileNetV2
    features = feature_extractor.predict(
        image_array,
        verbose=0
    )

    # 2. Transformasi fitur menggunakan StandardScaler
    features_scaled = scaler.transform(features)

    # 3. Prediksi menggunakan One-Class SVM
    hasil_screening = ocsvm.predict(features_scaled)

    # 4. Keputusan penyaringan
    diterima = hasil_screening[0] == 1

    return diterima



# =====================================================
# 9. PANEL UNGGAH GAMBAR
# =====================================================

with right:

    with st.container(key="upload_panel"):

        st.markdown(
            "<h3 style='color:#202b24;'>📤 Unggah Gambar Daun Cabai</h3>",
            unsafe_allow_html=True
        )

        st.markdown(
            "<p style='color:#6b746e;'>Pilih gambar daun cabai untuk diklasifikasikan</p>",
            unsafe_allow_html=True
        )

        uploaded_file = st.file_uploader(
            "Pilih gambar daun cabai",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )

        if uploaded_file is not None:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption="Gambar yang diunggah",
                use_container_width=True
            )

            if st.button(
                "🔍 Klasifikasikan Gambar",
                type="primary",
                use_container_width=True
            ):

                with st.spinner("Sedang menganalisis gambar..."):

                    # Persiapan gambar
                    image_resized = image.resize((224, 224))

                    image_array = np.array(
                        image_resized,
                        dtype=np.float32
                    )

                    image_array = (
                        tf.keras.applications.mobilenet_v2
                        .preprocess_input(image_array)
                    )

                    image_array = np.expand_dims(
                        image_array,
                        axis=0
                    )

                    
                    # Penyaringan menggunakan OCSVM
                    diterima = screening_gambar(image_array)

                    # Simpan informasi penyaringan
                    st.session_state["screening_accepted"] = diterima
                    st.session_state["uploaded_image"] = image


                    if diterima:

                        # Gambar lolos penyaringan
                        predictions = model.predict(
                            image_array,
                            verbose=0
                        )[0]

                        predicted_index = int(np.argmax(predictions))
                        predicted_class = class_names[predicted_index]
                        confidence = float(predictions[predicted_index]) * 100

                        st.session_state["prediction"] = predicted_class
                        st.session_state["confidence"] = confidence

                        st.success(
                            "Gambar lolos penyaringan dan berhasil diklasifikasikan!"
                        )

                    else:

                        # Gambar tidak lolos penyaringan
                        st.session_state.pop("prediction", None)
                        st.session_state.pop("confidence", None)

                        st.warning(
                            "INI BUKAN DAUN CABAI. "
                            "Pastikan gambar merupakan daun cabai yang sesuai."
                        )

        st.info(
            "🛡️ Pastikan gambar daun terlihat jelas dan fokus "
            "untuk membantu memperoleh hasil klasifikasi."
        )


# =====================================================
# 10. HASIL KLASIFIKASI
# =====================================================

st.html('<div id="klasifikasi"></div>')

st.html("""
<div class="white-section">

    <div class="section-heading judul-hasil">
    Hasil Klasifikasi
</div>

    <div class="section-line"></div>

</div>
""")

if "screening_accepted" in st.session_state:

    result_image = st.session_state["uploaded_image"]
    diterima = st.session_state["screening_accepted"]

    result_left, result_right = st.columns([1, 1])

    with result_left:

        st.html("""
        <div class="white-section">
            <div class="result-title">
                📊 Hasil Analisis Gambar
            </div>
        </div>
        """)

        st.image(
            result_image,
            use_container_width=True
        )

    with result_right:

        st.html("""
        <div class="white-section">
            <div class="result-title">
                💡 Informasi Hasil
            </div>
        </div>
        """)

        if diterima:

            predicted_class = st.session_state["prediction"]
            confidence = st.session_state["confidence"]

            information = class_information.get(
                predicted_class,
                {
                    "name": predicted_class.replace("_", " "),
                    "description": "Hasil klasifikasi gambar daun cabai."
                }
            )

            st.markdown(f"""
            <div class="rejection-box">
                <h3>Gambar Diterima oleh Sistem</h3>
                <p><b>Status:</b> Lolos penyaringan</p>
                <p><b>Kategori:</b> {information['name']}</p>
                <p><b>Tingkat kepercayaan:</b> {confidence:.2f}%</p>
                <p>{information["description"]}</p>
                <p>
                    Hasil ini merupakan prediksi model berdasarkan
                    gambar yang diunggah, bukan pengganti diagnosis
                    ahli pertanian.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.info(
                "Hasil ini merupakan prediksi model berdasarkan "
                "gambar yang diunggah, bukan pengganti diagnosis "
                "ahli pertanian."
            )

        else:

            st.markdown("""
            <div class="rejection-box">
                <h3>INI BUKAN DAUN CABAI.</h3>
                <p><b>Status:</b> Ditolak oleh sistem</p>
                <p>
                    Gambar tidak memenuhi kriteria penyaringan
                    berdasarkan karakteristik fitur yang dipelajari
                    dari data daun cabai.
                </p>
                <p>
                    <b>Saran:</b> Unggah gambar daun cabai yang jelas,
                    fokus, dan memiliki pencahayaan yang cukup.
                </p>
                <hr>
                <h4>Detail penyaringan:</h4>
            </div>
            """, unsafe_allow_html=True)

            st.info(
                "Gambar ditolak oleh sistem penyaringan OCSVM. "
                "Silakan unggah gambar daun cabai yang sesuai."
            )

            st.write("---")

else:

    st.html("""
    <div class="white-section">
        <p style="text-align:center; color:#6b746e;">
            Belum ada hasil analisis gambar.
            Silakan unggah gambar daun cabai terlebih dahulu.
        </p>
    </div>
    """)


# =====================================================
# 11. INFORMASI ENAM KATEGORI
# =====================================================

st.html('<div id="informasi"></div>')

st.html("""
<div class="section-heading judul-enam-kategori">
    6 Kategori Klasifikasi
</div>

<div class="section-line"></div>
""")

category_columns = st.columns(3)

for index, class_name in enumerate(class_names):

    information = class_information.get(
        class_name,
        {
            "name": class_name.replace("_", " "),
            "description": "Kategori klasifikasi daun cabai."
        }
    )

    with category_columns[index % 3]:

        st.markdown(
            f"""
            <div class="category-item">
                🌱 {index + 1}. {information["name"]}
                <div style="
                    font-size:12px;
                    font-weight:400;
                    margin-top:5px;
                    color:#627367;">
                    {information["description"]}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )


# =====================================================
# 12. FOOTER
# =====================================================

st.html('<div id="tentang"></div>')

st.markdown("""
<div class="footer">
    🌶️ <b>ChiliScan</b> - Sistem Identifikasi Penyakit Daun Cabai
    <br><br>
    Dikembangkan untuk mendukung pemanfaatan teknologi
    kecerdasan buatan di bidang pertanian Indonesia.
    <br><br>
    MobileNetV2 &nbsp; | &nbsp; AI Powered
</div>
""", unsafe_allow_html=True)
