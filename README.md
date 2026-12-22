# Klasifikasi Intent Pertanyaan Mahasiswa FAST (UAS NLP)
**I Gede Sathya Adi Wijaya (2313231015)**, Informatika IF23A, Pemrosesan Bahasa Alami (MKP04), UHN I Gusti Bagus Sugriwa Denpasar.

## Jalankan
    pip install -r requirements.txt
    streamlit run app.py          # model sudah tersedia, tanpa latih ulang
    python buat_data.py && python train.py   # opsional: ulangi tahap offline

## Berkas
- buat_data.py: data sintetis, umpan balik, uji sulit
- preprocessing.py: pembersihan teks (dipakai offline dan online)
- train.py: split, validasi, evaluasi, simpan model
- inferensi.py, app.py: validasi input, prediksi, log, koreksi
- models/: model_v1, model_v2 (vectorizer + model), config, label_map
- results/: bukti evaluasi. logs/: log anonim

## Contoh
Input "kapan pengisian KRS dibuka?" -> Output intent tanya_krs beserta jawaban template.

## Versi
v1: model UTS dilanjutkan. v2: ditambah normalisasi singkatan dan 12 koreksi.
Data: sintetis buatan sendiri (bukan data nyata). Pustaka: scikit-learn (BSD-3), Sastrawi (MIT).
