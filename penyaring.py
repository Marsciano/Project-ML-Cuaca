"""Menolak foto yang tidak mirip dengan data latih cuaca.
Jalankan sekali di laptop: python penyaring.py"""
from pathlib import Path
import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
BERKAS = ROOT / "model" / "penyaring.npz"

def ekstraktor():
    return tf.keras.applications.MobileNetV2(
        input_shape=(160, 160, 3), include_top=False, weights="imagenet", pooling="avg")

def ciri(model, batch):          # batch piksel 0-255 ukuran 160x160
    v = model.predict(batch / 127.5 - 1, verbose=0)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)

def skor(v, acuan):              # rata-rata kemiripan dengan 5 foto latih terdekat
    return np.sort(v @ acuan.T, axis=1)[:, -5:].mean(axis=1)

def baca(path):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(img, (160, 160))

if __name__ == "__main__":
    model = ekstraktor()

    def semua(split):
        paths = [str(p) for p in sorted((ROOT / "dataset_cuaca" / split).glob("*/*.jpg"))
                 if not p.name.startswith("aug_")]
        ds = tf.data.Dataset.from_tensor_slices(paths).map(baca).batch(32)
        return np.concatenate([ciri(model, b) for b in ds])

    acuan = semua("train")
    ambang = np.percentile(skor(semua("val"), acuan), 2)   # 98% foto cuaca lolos
    np.savez_compressed(BERKAS, acuan=acuan.astype("float16"), ambang=ambang)
    print(f"Tersimpan: {BERKAS} | ambang = {ambang:.3f}")
