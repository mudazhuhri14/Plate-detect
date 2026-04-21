# 🚗 License Plate Detection System

Sistem deteksi plat nomor kendaraan berbasis **YOLOv8** dengan antarmuka web menggunakan **Gradio**. Proyek ini merupakan bagian dari capstone AI Engineering — fine-tuning model YOLO untuk mendeteksi dan memotong area plat nomor secara otomatis dari foto kendaraan.

---

## 📁 Struktur Proyek

```
├── main_plate.py        # Entry point — UI Gradio
├── plate_function.py    # Logika inferensi & anotasi
├── best_plate.pt        # Model YOLOv8 hasil fine-tuning
├── cropped_plates/      # Folder output crop plat (auto-generated)
└── README.md
```

---

## ⚙️ AI Engineering Workflow

```
Raw Data (foto kendaraan)
        ↓
  Data Labeling (plat nomor → class: "plate")
        ↓
  Fine-tuning YOLOv8 (best_plate.pt)
        ↓
  Inferensi (plate_function.py)
        ↓
  Output: bounding box + crop + summary
        ↓
  Deployment via Gradio (main_plate.py)
```

---

## 🧠 Cara Kerja

1. **User upload** foto kendaraan via UI Gradio.
2. **`detect_plate()`** dipanggil → gambar di-pass ke model YOLO.
3. Model memprediksi bounding box untuk setiap objek bertipe `"plate"`.
4. Sistem:
   - Menggambar kotak anotasi di atas gambar asli.
   - Memotong area plat pertama yang terdeteksi.
   - Menyimpan crop ke folder `cropped_plates/`.
   - Menampilkan ringkasan deteksi & status HTML berwarna.

---

## 🚀 Instalasi & Menjalankan

### 1. Clone / Siapkan Folder Proyek

```bash
git clone <repo-url>
cd license-plate-detection
```

### 2. Install Dependencies

```bash
pip install ultralytics gradio opencv-python pillow numpy
```

### 3. Sesuaikan Path Model

Di `plate_function.py`, ubah path model sesuai lokasi file `best_plate.pt` kamu:

```python
# Sebelum
MODEL = YOLO("D:/Muda Punya/Purwadhika/Modul 4/GLASS-DEFECT/best_plate.pt")

# Sesudah (gunakan path relatif)
MODEL = YOLO("best_plate.pt")
```

### 4. Jalankan Aplikasi

```bash
python main_plate.py
```

Buka browser di `http://127.0.0.1:7860`

---

## 📦 Dependencies

| Package       | Fungsi                              |
|---------------|-------------------------------------|
| `ultralytics` | YOLOv8 model inference              |
| `gradio`      | Web UI                              |
| `opencv-python` | Anotasi gambar (bounding box)     |
| `Pillow`      | Manipulasi gambar (PIL Image)       |
| `numpy`       | Konversi array gambar               |

---

## 🖥️ Output Aplikasi

| Output             | Keterangan                                      |
|--------------------|-------------------------------------------------|
| **Detection Result** | Gambar asli dengan bounding box plat           |
| **Crop Plat**        | Potongan area plat nomor pertama               |
| **Summary**          | Jumlah objek per kelas yang terdeteksi         |
| **Status**           | Pesan berwarna: terdeteksi / tidak terdeteksi  |

---

## 🔧 Konfigurasi Model

```python
# Threshold confidence (plate_function.py)
results = MODEL.predict(source=image, save=False, conf=0.3)
#                                                        ↑
#                                          Naikkan untuk hasil lebih presisi
#                                          Turunkan untuk deteksi lebih sensitif
```

- **`conf=0.3`** → Model hanya menampilkan deteksi dengan keyakinan ≥ 30%.
- Disarankan **`conf=0.5`** untuk produksi agar mengurangi false positive.

---

## 📌 Catatan Pengembangan

- Model saat ini hanya mendeteksi **1 kelas**: `plate`.
- Crop yang disimpan adalah **plat pertama** yang terdeteksi per gambar.
- Untuk multi-plat, logika `first_crop` perlu dimodifikasi agar menyimpan semua crop.
- Fine-tuning dilakukan menggunakan dataset kustom — pastikan `best_plate.pt` tersedia di direktori proyek.

---

## 👤 Author

**Muda** — AI Engineering Student, Purwadhika Digital Technology School  
Modul 4 Capstone Project
