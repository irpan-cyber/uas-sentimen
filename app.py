import os, re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, confusion_matrix,
                             ConfusionMatrixDisplay, classification_report)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

st.set_page_config(page_title="Analisis Sentimen", layout="wide")
st.title("Analisis sentimen ulasan Xiaomi 18 Pro / Pro Max")

KELAS = ["Negatif", "Netral", "Positif"]
WARNA = {"Positif": "#1b9e5a", "Netral": "#6b7b8c", "Negatif": "#b3203a"}

KAMUS_SLANG = {
    "gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak", "tdk": "tidak",
    "yg": "yang", "bgt": "banget", "bgs": "bagus", "mantul": "mantap", "jg": "juga",
    "dgn": "dengan", "utk": "untuk", "udh": "sudah", "sdh": "sudah", "blm": "belum",
    "krn": "karena", "tp": "tapi", "klo": "kalau", "kalo": "kalau", "bs": "bisa",
    "org": "orang", "dr": "dari", "sy": "saya", "gw": "saya", "gue": "saya", "aq": "aku",
    "pake": "pakai", "emg": "memang", "mhl": "mahal", "ngelag": "lag", "hp": "ponsel",
}
EMOJI_MAP = {"😍": " suka ", "❤": " suka ", "😡": " marah ", "😭": " sedih ",
             "👍": " bagus ", "🔥": " mantap ", "😢": " sedih ", "🤮": " jelek "}
STOPWORD = {"yang", "di", "ke", "dari", "dan", "ini", "itu", "untuk", "pada", "dengan",
            "saya", "aku", "sih", "nih", "deh", "ya", "kok", "lah", "juga", "sangat",
            "banget", "tapi", "jadi", "sudah", "karena", "atau", "nya", "kak", "bang"}
LEX = {
    "bagus": 2, "mantap": 2, "keren": 2, "suka": 2, "cantik": 2, "cakep": 2, "enak": 2,
    "puas": 2, "worth": 2, "kece": 2, "dewa": 2, "juara": 2, "premium": 2, "mewah": 2,
    "solid": 1, "kencang": 2, "ngebut": 2, "halus": 2, "mulus": 2, "jernih": 2, "terang": 1,
    "tajam": 1, "awet": 2, "irit": 2, "hemat": 2, "murah": 1, "sempurna": 3, "ganteng": 2,
    "recommended": 2, "rekomended": 2, "alhamdulillah": 1, "nyaman": 2, "lancar": 2,
    "terbaik": 2, "unggul": 2, "lengkap": 1, "gahar": 2, "stabil": 1, "responsif": 2,
    "mahal": -2, "kemahalan": -2, "jelek": -2, "panas": -2, "boros": -2, "lag": -2,
    "lemot": -2, "kecewa": -2, "zonk": -3, "gagal": -2, "ribet": -1, "bohong": -3,
    "nyesel": -2, "menyesal": -2, "sayang": -1, "kalah": -1, "murahan": -2, "plastik": -1,
    "lemah": -2, "ampas": -3, "sampah": -3, "burik": -2, "norak": -2, "aneh": -1,
    "susah": -1, "sulit": -1, "rusak": -3, "bocor": -2, "bug": -2, "error": -2, "eror": -2,
    "pelit": -2, "overprice": -2, "ketinggalan": -1, "telat": -1, "lama": -1, "sedih": -1,
    "malah": -1, "cuma": -1, "doang": -1, "bosan": -1, "bosen": -1, "berat": -1,
    "parah": -2, "buruk": -2,
        # ---- tambahan positif (gaul, teknis, Inggris) ----
    "gokil": 2, "mantab": 2, "jos": 2, "josss": 2, "gacor": 2, "kinclong": 1, "elegan": 2,
    "smooth": 2, "tangguh": 2, "andalan": 1, "terjangkau": 1, "memuaskan": 2, "memukau": 2,
    "mengesankan": 2, "betah": 2, "adem": 1, "canggih": 2, "inovatif": 2, "unik": 1,
    "senang": 1, "bangga": 2, "wow": 1, "greget": 1, "kilat": 1, "cepat": 1, "sip": 1,
    "oke": 1, "mulus": 2, "love": 2, "best": 2, "good": 1, "great": 1, "nice": 1,
    "amazing": 2, "awesome": 2, "perfect": 2, "worthy": 2, "cocok": 1, "layak": 1,
    "sesuai": 1, "berguna": 1, "bermanfaat": 1, "lega": 1, "bersih": 1, "futuristik": 1,

    # ---- tambahan negatif (gaul, teknis, Inggris) ----
    "kentang": -2, "ngadat": -2, "hang": -2, "freeze": -2, "crash": -2, "overheat": -2,
    "kepanasan": -2, "ngedrop": -2, "drop": -1, "bloatware": -2, "iklan": -1, "mengganggu": -2,
    "nyebelin": -2, "ngeselin": -2, "kesel": -2, "jengkel": -2, "bete": -1, "capek": -1,
    "malas": -1, "mubazir": -2, "gimmick": -1, "gimik": -1, "standar": -1, "biasa": -1,
    "mengecewakan": -2, "ngecewain": -2, "ancur": -2, "hancur": -2, "payah": -2, "bapuk": -2,
    "cupu": -1, "lebay": -1, "alay": -1, "jadul": -1, "kuno": -1, "selangit": -2,
    "mencekik": -2, "boncos": -2, "bokek": -1, "rugi": -2, "penipu": -3, "tipu": -3,
    "nipu": -3, "scam": -3, "hoax": -2, "retak": -2, "pecah": -2, "baret": -1,
    "kampret": -2, "sialan": -2, "overpriced": -2, "expensive": -1, "bad": -2, "worst": -3,
    "trash": -3, "disappointed": -2, "slow": -1, "laggy": -2, "heavy": -1, "kecewa": -2,
}
NEGASI = {"tidak", "bukan", "jangan", "belum", "kurang"}


def bersihkan(teks):
    teks = str(teks).lower()
    for simbol, kata in EMOJI_MAP.items():
        teks = teks.replace(simbol, kata)
    teks = re.sub(r"http\S+|@\w+|#\w+", " ", teks)
    teks = re.sub(r"(.)\1{2,}", r"\1", teks)
    teks = re.sub(r"[^a-z\s]", " ", teks)
    kata = [KAMUS_SLANG.get(k, k) for k in teks.split()]
    return " ".join(k for k in kata if k not in STOPWORD)


def fitur(teks):
    kata = teks.split()
    pos = neg = 0.0
    for i, k in enumerate(kata):
        b = LEX.get(k, 0)
        if b and i > 0 and kata[i - 1] in NEGASI:
            b = -b
        if b > 0:
            pos += b
        elif b < 0:
            neg += -b
    return pos, neg


def normalisasi(df):
    for nama in ["ulasan", "content", "text", "komentar"]:
        if nama in df.columns:
            df = df.rename(columns={nama: "ulasan"})
            break
    else:
        st.error("CSV harus punya kolom teks bernama ulasan, content, text, atau komentar.")
        return None
    return df.dropna(subset=["ulasan"]).drop_duplicates(subset="ulasan").reset_index(drop=True)


def muat_tf():
    try:
        import tensorflow as tf
        return tf
    except Exception as e:
        st.error("TensorFlow tidak bisa dimuat di komputer ini (" + str(e)[:160] + "). "
                 "Jalankan aplikasi di Streamlit Cloud atau Colab.")
        return None


S = st.session_state
tabs = st.tabs(["1. Dataset", "2. Preprocessing", "3. K-Means", "4. CNN", "5. Coba kalimat"])

# ------------------------------------------------------------------ 1
with tabs[0]:
    up = st.file_uploader("Unggah CSV (kolom: ulasan atau content)", type="csv")
    if up is not None:
        d = normalisasi(pd.read_csv(up))
        if d is not None:
            S["raw"] = d
    if os.path.exists("dataset_ulasan.csv"):
        if st.button("Pakai dataset_ulasan.csv (komentar YouTube)"):
            d = normalisasi(pd.read_csv("dataset_ulasan.csv"))
            if d is not None:
                S["raw"] = d
    if "raw" in S:
        n = len(S["raw"])
        st.metric("Jumlah data", n)
        st.success("Memenuhi syarat minimal 1000 data.") if n >= 1000 else st.warning("Kurang dari 1000 data.")
        st.dataframe(S["raw"].head(20), use_container_width=True)
    else:
        st.info("Unggah CSV atau pakai dataset_ulasan.csv untuk memulai.")

# ------------------------------------------------------------------ 2
with tabs[1]:
    if "raw" not in S:
        st.info("Siapkan dataset di tab 1 dulu.")
    else:
        if st.button("Jalankan preprocessing"):
            d = S["raw"].copy()
            d["bersih"] = d["ulasan"].apply(bersihkan)
            d = d[d["bersih"].str.split().apply(len) >= 3]
            d = d.drop_duplicates(subset="bersih").reset_index(drop=True)
            S["clean"] = d
            for k in ("lab", "cnn"):
                S.pop(k, None)
        st.caption("Langkah: huruf kecil, emoji menjadi kata, hapus URL/mention, normalisasi slang, "
                   "hapus stopword. Kata negasi (tidak, bukan, jangan, belum, kurang) dipertahankan.")
        if "clean" in S:
            c1, c2 = st.columns(2)
            c1.metric("Data mentah", len(S["raw"]))
            c2.metric("Data setelah dibersihkan", len(S["clean"]))
            st.dataframe(S["clean"][["ulasan", "bersih"]].sample(10, random_state=1),
                         use_container_width=True)

# ------------------------------------------------------------------ 3
with tabs[2]:
    if "clean" not in S:
        st.info("Jalankan preprocessing di tab 2 dulu.")
    else:
        if st.button("Jalankan K-Means (k = 3)"):
            d = S["clean"].copy()
            d[["pos", "neg"]] = d["bersih"].apply(lambda t: pd.Series(fitur(t)))
            d["selisih"] = d["pos"] - d["neg"]
            X = d[["selisih"]].values
            ks = list(range(2, 7))
            ine, sil = [], []
            for k in ks:
                km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
                ine.append(km.inertia_)
                sil.append(silhouette_score(X, km.labels_))
            d["cluster"] = KMeans(n_clusters=3, init=np.array([[-2.0], [0.0], [2.0]]),
            n_init=1).fit_predict(X)
            d["selisih"] = d["pos"] - d["neg"]
            urut = d.groupby("cluster")["selisih"].mean().sort_values().index.tolist()
            d["label"] = d["cluster"].map({urut[0]: "Negatif", urut[1]: "Netral", urut[2]: "Positif"})
            S["lab"] = d
            S["elbow"] = (ks, ine, sil)
            S.pop("cnn", None)
        if "lab" in S:
            d = S["lab"]
            ks, ine, sil = S["elbow"]
            f, ax = plt.subplots(1, 2, figsize=(9, 3))
            ax[0].plot(ks, ine, marker="o"); ax[0].set_title("Elbow"); ax[0].set_xlabel("k")
            ax[1].plot(ks, sil, marker="o"); ax[1].set_title("Silhouette"); ax[1].set_xlabel("k")
            st.pyplot(f)

            rng = np.random.default_rng(0)
            f, ax = plt.subplots(1, 2, figsize=(12, 4.2))
            for lab, w in WARNA.items():
                m = d["label"] == lab
                ax[0].scatter(d.loc[m, "pos"] + rng.normal(0, .06, m.sum()),
                              d.loc[m, "neg"] + rng.normal(0, .06, m.sum()),
                              s=10, c=w, label=lab, alpha=.6)
            ax[0].set_xlabel("skor positif"); ax[0].set_ylabel("skor negatif")
            ax[0].set_title("Sebaran cluster K-Means"); ax[0].legend()
            dist = d["label"].value_counts()
            ax[1].bar(dist.index, dist.values, color=[WARNA[l] for l in dist.index])
            ax[1].set_title("Distribusi sentimen hasil cluster")
            st.pyplot(f)

            tf_ = TfidfVectorizer(min_df=3)
            T = tf_.fit_transform(d["bersih"])
            terms = np.array(tf_.get_feature_names_out())
            for lab in ["Positif", "Netral", "Negatif"]:
                idx = np.where(d["label"] == lab)[0]
                top = np.asarray(T[idx].mean(axis=0)).ravel().argsort()[::-1][:10]
                with st.expander(f"{lab} ({len(idx)} komentar): kata khas dan contoh"):
                    st.write("Kata khas: " + ", ".join(terms[top]))
                    for t in d.loc[idx, "ulasan"].sample(min(4, len(idx)), random_state=2):
                        st.write("- " + t[:160].replace("\n", " "))
            st.caption("Label berasal dari K-Means + lexicon (pseudo-label), bukan anotasi manusia.")

# ------------------------------------------------------------------ 4
with tabs[3]:
    if "lab" not in S:
        st.info("Jalankan K-Means di tab 3 dulu.")
    else:
        epochs = st.slider("Jumlah epoch", 5, 30, 15)
        if st.button("Latih CNN"):
            tf = muat_tf()
            if tf is not None:
                layers, models = tf.keras.layers, tf.keras.models
                d = S["lab"]
                tf.random.set_seed(42); np.random.seed(42)
                y = d["label"].map({k: i for i, k in enumerate(KELAS)}).values
                Xtr_t, Xte_t, ytr, yte = train_test_split(
                    np.array(d["bersih"].tolist()), y, test_size=0.25, random_state=42, stratify=y)
                MAX_VOCAB, MAX_LEN = 3000, 30
                vec = layers.TextVectorization(max_tokens=MAX_VOCAB, output_sequence_length=MAX_LEN)
                vec.adapt(tf.constant(Xtr_t))
                Xtr = vec(tf.constant(Xtr_t)).numpy()
                Xte = vec(tf.constant(Xte_t)).numpy()
                model = models.Sequential([
                    layers.Input(shape=(MAX_LEN,)),
                    layers.Embedding(MAX_VOCAB, 64),
                    layers.Conv1D(64, 3, activation="relu"),
                    layers.GlobalMaxPooling1D(),
                    layers.Dropout(0.5),
                    layers.Dense(32, activation="relu"),
                    layers.Dense(3, activation="softmax"),
                ])
                model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                              metrics=["accuracy"])
                bobot = compute_class_weight("balanced", classes=np.unique(ytr), y=ytr)
                with st.spinner("Melatih CNN..."):
                    hist = model.fit(Xtr, ytr, epochs=epochs, batch_size=32,
                                     validation_split=0.2,
                                     class_weight={i: w for i, w in enumerate(bobot)}, verbose=0)
                pred = model.predict(Xte, verbose=0).argmax(axis=1)
                S["cnn"] = dict(model=model, vec=vec, hist=hist.history, pred=pred, yte=yte,
                                n_tr=len(Xtr_t), n_te=len(Xte_t))
        if "cnn" in S:
            r = S["cnn"]
            st.write(f"Data latih: {r['n_tr']} | Data uji: {r['n_te']} (split 75:25, stratified)")
            rep = classification_report(r["yte"], r["pred"], target_names=KELAS,
                                        zero_division=0, output_dict=True)
            st.dataframe(pd.DataFrame(rep).T.round(3), use_container_width=True)
            f, ax = plt.subplots(1, 3, figsize=(16, 4))
            ax[0].plot(r["hist"]["accuracy"], label="latih")
            ax[0].plot(r["hist"]["val_accuracy"], label="validasi")
            ax[0].set_title("Akurasi per epoch"); ax[0].legend()
            ax[1].plot(r["hist"]["loss"], label="latih")
            ax[1].plot(r["hist"]["val_loss"], label="validasi")
            ax[1].set_title("Loss per epoch"); ax[1].legend()
            ConfusionMatrixDisplay(confusion_matrix(r["yte"], r["pred"], labels=[0, 1, 2]),
                                   display_labels=KELAS).plot(ax=ax[2], cmap="Blues", colorbar=False)
            ax[2].set_title("Confusion matrix")
            plt.tight_layout()
            st.pyplot(f)
            st.caption("Skor mengukur kemiripan CNN dengan label K-Means + lexicon (pseudo-label). "
                       "Data tidak seimbang, jadi lihat macro avg dan F1 per kelas.")

# ------------------------------------------------------------------ 5
with tabs[4]:
    if "cnn" not in S:
        st.info("Latih CNN di tab 4 dulu.")
    else:
        kal = st.text_input("Ketik komentar", "Kameranya mantap banget, layarnya juga bagus")
        if kal.strip():
            import tensorflow as tf
            r = S["cnn"]
            prob = r["model"].predict(r["vec"](tf.constant([bersihkan(kal)])).numpy(), verbose=0)[0]
            lab = KELAS[int(prob.argmax())]
            st.subheader(f"Sentimen: {lab}")
            f, ax = plt.subplots(figsize=(5, 2.2))
            ax.barh(KELAS, prob, color=[WARNA[k] for k in KELAS]); ax.set_xlim(0, 1)
            st.pyplot(f)
            st.caption("Teks setelah dibersihkan: " + (bersihkan(kal) or "(kosong)"))
