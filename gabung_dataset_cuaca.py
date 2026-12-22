import hashlib, io, random, shutil, zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from PIL import Image

# Kedua zip ditaruh satu folder dengan skrip ini
SUMBER = Path(__file__).resolve().parent
ZIPS = [SUMBER / "archive.zip", SUMBER / "archive (1).zip"]
OUT = SUMBER / "dataset_cuaca"
KELAS = {"cloudy", "lightning", "rain", "snow", "sunrise"}

shutil.rmtree(OUT, ignore_errors=True)
data = defaultdict(list)   # kelas -> [(zip, nama_file)]
terlihat = set()
duplikat = rusak = 0

for z in ZIPS:
    with zipfile.ZipFile(z) as arsip:
        for nama in sorted(arsip.namelist()):
            p = PurePosixPath(nama)
            kelas = p.parent.name.lower()      # nama folder = nama kelas
            if nama.endswith("/") or kelas not in KELAS:
                continue
            isi = arsip.read(nama)
            sidik = hashlib.md5(isi).hexdigest()
            if sidik in terlihat:
                duplikat += 1
                continue
            try:
                Image.open(io.BytesIO(isi)).convert("RGB")
            except Exception:
                rusak += 1
                continue
            terlihat.add(sidik)
            data[kelas].append((z, nama))

kosong = KELAS - set(data)
assert not kosong, f"Kelas tidak ditemukan: {kosong}"

# Bagi tiap kelas: 70% train, 15% val, 15% test
random.seed(42)
arsip = {z: zipfile.ZipFile(z) for z in ZIPS}
for kelas in sorted(data):
    files = data[kelas]
    random.shuffle(files)
    n = len(files)
    a, b = int(0.70 * n), int(0.85 * n)
    bagian = {"train": files[:a], "val": files[a:b], "test": files[b:]}
    for split, daftar in bagian.items():
        folder = OUT / split / kelas
        folder.mkdir(parents=True, exist_ok=True)
        for i, (z, nama) in enumerate(daftar):
            img = Image.open(io.BytesIO(arsip[z].read(nama))).convert("RGB")
            img.save(folder / f"{kelas}_{i:05d}.jpg", quality=95)
    print(f"{kelas:10s} total={n:5d} " + " ".join(f"{s}={len(d)}" for s, d in bagian.items()))

print(f"Duplikat dilewati: {duplikat}, file rusak dilewati: {rusak}")
