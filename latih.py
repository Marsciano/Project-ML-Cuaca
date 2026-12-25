import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")              # grafik langsung disimpan ke file
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

ROOT = Path(__file__).resolve().parent
DATA, MODEL, HASIL = ROOT / "dataset_cuaca", ROOT / "model", ROOT / "hasil"
UKURAN, BATCH, EPOCH = 160, 32, 30
KELAS = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
MODEL.mkdir(exist_ok=True)
HASIL.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(42)

def baca(path, label):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (UKURAN, UKURAN)), label   # piksel 0-255

def dataset(split, acak=False, hanya_asli=False):
    paths, labels = [], []
    for i, kelas in enumerate(KELAS):
        for f in sorted((DATA / split / kelas).glob("*.jpg")):
            if hanya_asli and f.name.startswith("aug_"):
                continue
            paths.append(str(f))
            labels.append(i)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if acak:
        ds = ds.shuffle(len(paths), seed=42)
    ds = ds.map(baca, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(tf.data.AUTOTUNE), np.array(labels)

# Pra-pemrosesan ditaruh DI DALAM model, jadi aplikasi cukup resize gambar
def buat_ann():
    return models.Sequential([
        layers.Input((UKURAN, UKURAN, 3)),
        layers.Resizing(64, 64),
        layers.Rescaling(1 / 255),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dense(128, activation="relu"),
        layers.Dense(len(KELAS), activation="softmax"),
    ])

def buat_cnn():
    m = models.Sequential([layers.Input((UKURAN, UKURAN, 3)), layers.Rescaling(1 / 255)])
    for f in (32, 64, 128):
        m.add(layers.Conv2D(f, 3, activation="relu"))
        m.add(layers.MaxPooling2D())
    m.add(layers.Flatten())
    m.add(layers.Dense(64, activation="relu"))
    m.add(layers.Dense(len(KELAS), activation="softmax"))
    return m

def buat_cnn_perbaikan():
    m = models.Sequential([layers.Input((UKURAN, UKURAN, 3)), layers.Rescaling(1 / 255)])
    for f in (32, 64, 128, 256):
        m.add(layers.Conv2D(f, 3, padding="same", activation="relu",
                            kernel_regularizer=regularizers.l2(1e-4)))
        m.add(layers.BatchNormalization())
        m.add(layers.MaxPooling2D())
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dropout(0.4))
    m.add(layers.Dense(len(KELAS), activation="softmax"))
    return m

def buat_mobilenet():
    dasar = tf.keras.applications.MobileNetV2(
        input_shape=(UKURAN, UKURAN, 3), include_top=False, weights="imagenet")
    dasar.trainable = False
    masuk = layers.Input((UKURAN, UKURAN, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(masuk)      # rentang -1 sampai 1
    x = dasar(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    keluar = layers.Dense(len(KELAS), activation="softmax")(x)
    return models.Model(masuk, keluar), dasar

def latih(model, train, val, lr=1e-3, epoch=EPOCH):
    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True)
    return model.fit(train, validation_data=val, epochs=epoch, callbacks=[stop]).history

def grafik(nama, riwayat):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, kunci in zip(ax, ("accuracy", "loss")):
        a.plot(riwayat[kunci], label="train")
        a.plot(riwayat["val_" + kunci], label="val")
        a.set_title(f"{nama} - {kunci}")
        a.set_xlabel("epoch")
        a.legend()
    fig.tight_layout()
    fig.savefig(HASIL / f"grafik_{nama}.png")
    plt.close(fig)

val, y_val = dataset("val")
test, y_test = dataset("test")
train_asli, _ = dataset("train", acak=True, hanya_asli=True)
train_aug, _ = dataset("train", acak=True)

ringkasan, terbaik = [], 0
for nama in ("ann", "cnn", "cnn_perbaikan", "mobilenetv2"):
    print(f"\n===== {nama} =====")
    if nama == "mobilenetv2":
        model, dasar = buat_mobilenet()
        riwayat = latih(model, train_aug, val)
        dasar.trainable = True                     # fine-tuning
        for lapisan in dasar.layers[:-30]:
            lapisan.trainable = False
        lanjut = latih(model, train_aug, val, lr=1e-5, epoch=10)
        riwayat = {k: riwayat[k] + lanjut[k] for k in lanjut}
    else:
        model = {"ann": buat_ann, "cnn": buat_cnn, "cnn_perbaikan": buat_cnn_perbaikan}[nama]()
        # ANN dan CNN dasar: data asli saja (kondisi sebelum perbaikan)
        riwayat = latih(model, train_aug if nama == "cnn_perbaikan" else train_asli, val)

    grafik(nama, riwayat)
    akurasi_val = model.evaluate(val, verbose=0)[1]
    prediksi = model.predict(test).argmax(axis=1)
    akurasi_test = accuracy_score(y_test, prediksi)
    laporan = classification_report(y_test, prediksi, target_names=KELAS, digits=4, zero_division=0)
    print(laporan)
    (HASIL / f"laporan_{nama}.txt").write_text(laporan)
    ConfusionMatrixDisplay.from_predictions(
        y_test, prediksi, display_labels=KELAS, xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(HASIL / f"confusion_{nama}.png")
    plt.close()

    model.save(MODEL / f"{nama}.keras")
    ringkasan.append(f"{nama},{akurasi_val:.4f},{akurasi_test:.4f}")
    if akurasi_val > terbaik:                      # dipilih dari data validasi
        terbaik = akurasi_val
        model.save(MODEL / "model_terbaik.keras")

(MODEL / "kelas.json").write_text(json.dumps(KELAS))
(HASIL / "perbandingan.csv").write_text("model,akurasi_val,akurasi_test\n" + "\n".join(ringkasan))
print("\n" + (HASIL / "perbandingan.csv").read_text())
