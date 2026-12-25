<p align="center">
  <img src="banner.svg" alt="CuacaKita, pengenalan cuaca dari foto" width="100%">
</p>

<h3 align="center"><a href="https://project-ml-cuaca-julian.streamlit.app/">Coba aplikasinya</a></h3>

CuacaKita adalah proyek Ujian Akhir Praktikum Machine Learning yang saya buat untuk mengenali kondisi cuaca dari gambar. Unggah foto atau ambil langsung dari kamera, lalu aplikasi menampilkan tebakan cuacanya, tingkat keyakinannya, dan saran singkat.

## Apa yang bisa dikenali?

| Cuaca | Saran dari aplikasi |
|---|---|
| Berawan | Bawa payung untuk berjaga-jaga |
| Petir | Berlindung di dalam ruangan |
| Hujan | Bawa payung atau jas hujan |
| Salju | Pakai pakaian hangat |
| Matahari terbit | Waktu yang pas untuk beraktivitas di luar |

Foto yang tidak terlihat seperti cuaca akan ditandai "Bukan foto cuaca".

## Di balik layar

Saya menggabungkan dua dataset dan mengambil lima kelas, sehingga terkumpul **2.349 gambar asli** setelah duplikat dibuang. Data latihnya kemudian saya perbanyak lewat augmentasi menjadi 4.500 gambar, 900 untuk tiap kelas. Data validasi (352) dan uji (355) tetap asli.

```mermaid
flowchart LR
    A[Dua dataset] --> B[Pilih 5 kelas<br>buang duplikat]
    B --> C[Latih, validasi, uji]
    C --> D[Augmentasi<br>data latih]
    D --> E[Latih dan<br>bandingkan model]
    E --> F[Aplikasi Streamlit]
```

Saya membandingkan empat model:

1. **ANN**, sebagai titik awal perbandingan.
2. **CNN**, dilatih dengan data asli.
3. **CNN perbaikan**, dengan augmentasi, dropout, L2, dan early stopping.
4. **MobileNetV2**, memakai transfer learning dan fine-tuning.

Hasil lengkapnya bisa dilihat di tab **Tentang model** pada aplikasi atau di folder [`hasil`](hasil).

## Grafik latih

Akurasi dan loss selama pelatihan, untuk data latih dan validasi.

**ANN**

![Grafik latih ANN](hasil/grafik_ann.png)

**CNN**

![Grafik latih CNN](hasil/grafik_cnn.png)

**CNN perbaikan**

![Grafik latih CNN perbaikan](hasil/grafik_cnn_perbaikan.png)

**MobileNetV2**

![Grafik latih MobileNetV2](hasil/grafik_mobilenetv2.png)

## Hasil pengujian

Confusion matrix menunjukkan kelas mana yang tertukar.

| ANN | CNN |
|:---:|:---:|
| ![Confusion matrix ANN](hasil/confusion_ann.png) | ![Confusion matrix CNN](hasil/confusion_cnn.png) |
| **CNN perbaikan** | **MobileNetV2** |
| ![Confusion matrix CNN perbaikan](hasil/confusion_cnn_perbaikan.png) | ![Confusion matrix MobileNetV2](hasil/confusion_mobilenetv2.png) |

## Yang masih bisa diperbaiki

Foto petir dan salju berasal dari satu dataset, sedangkan berawan dan matahari terbit dari dataset lain, jadi model mungkin ikut mengenali ciri sumbernya. Penolakan foto bukan cuaca juga belum sempurna, terutama untuk foto luar ruangan.

## Sumber dataset

- Weather dataset:
  - https://www.kaggle.com/datasets/pratik2901/multiclass-weather-dataset
  - https://www.kaggle.com/datasets/jehanbhathena/weather-dataset?select=dataset
