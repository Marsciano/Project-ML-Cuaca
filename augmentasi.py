import random
from pathlib import Path
from PIL import Image, ImageEnhance

TRAIN = Path(__file__).resolve().parent / "dataset_cuaca" / "train"
TARGET = 900   # jumlah gambar latih per kelas (asli + augmentasi)

def augmentasi(img):
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.rotate(random.uniform(-8, 8), resample=Image.BILINEAR)
    # potong bagian tengah (zoom) agar sudut hitam hasil rotasi hilang
    w, h = img.size
    s = random.uniform(0.72, 0.80)
    cw, ch = int(w * s), int(h * s)
    x, y = (w - cw) // 2, (h - ch) // 2
    img = img.crop((x, y, x + cw, y + ch))
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.85, 1.15))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.15))
    return img

assert TRAIN.exists(), "Jalankan gabung_dataset_cuaca.py dulu"
random.seed(42)
total = 0
for folder in sorted(p for p in TRAIN.iterdir() if p.is_dir()):
    for lama in folder.glob("aug_*.jpg"):   # aman dijalankan berulang
        lama.unlink()
    asli = sorted(folder.glob("*.jpg"))
    random.shuffle(asli)
    for i in range(max(0, TARGET - len(asli))):
        with Image.open(asli[i % len(asli)]) as img:
            augmentasi(img.convert("RGB")).save(folder / f"aug_{i:05d}.jpg", quality=95)
    n = len(list(folder.glob("*.jpg")))
    total += n
    print(f"{folder.name:10s} asli={len(asli):4d} augmentasi={n - len(asli):4d} total={n}")

lain = len(list(TRAIN.parent.glob("val/*/*.jpg"))) + len(list(TRAIN.parent.glob("test/*/*.jpg")))
print(f"Train={total}, val+test={lain}, TOTAL={total + lain}")
