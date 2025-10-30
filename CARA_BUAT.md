# 📝 Panduan Lengkap: Cara Membuat Aplikasi Face Recognition

## 🎯 Overview

Aplikasi Face Recognition ini dibuat menggunakan **Python** dan **OpenCV** untuk mendeteksi dan mengenali wajah secara real-time. Aplikasi terdiri dari 2 bagian utama:
1. **Sistem Registrasi Wajah** (`tambah_wajah.py`)
2. **Sistem Pengenalan Wajah** (`deteksi_wajah.py`)

---

## 🛠️ Teknologi yang Digunakan

### 1. **Python**
- Bahasa pemrograman utama
- Python 3.7 atau lebih tinggi

### 2. **OpenCV (cv2)**
- Library untuk computer vision
- Menggunakan Haar Cascade untuk deteksi wajah
- `cv2.VideoCapture(0)` untuk akses webcam
- `cv2.CascadeClassifier` untuk deteksi wajah

### 3. **NumPy**
- Library untuk operasi array dan matematika
- Digunakan untuk menggabungkan hasil deteksi wajah

### 4. **Pickle**
- Library Python untuk serialisasi data
- Menyimpan database wajah dalam format binary

---

## 🏗️ Arsitektur Aplikasi

### **File 1: tambah_wajah.py (Registrasi Wajah)**

#### **Fitur Utama:**
1. **Deteksi Wajah** - Menggunakan Haar Cascade
2. **Validasi Kualitas** - Mengecek blur menggunakan Laplacian
3. **Penyimpanan** - Menyimpan ke database dan folder foto
4. **Progress Tracking** - Menampilkan progress pengambilan foto

#### **Cara Kerja:**
```python
# 1. Load Haar Cascade untuk deteksi wajah
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# 2. Deteksi wajah dari frame video
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))

# 3. Validasi kualitas wajah (cek blur)
blur_score = cv2.Laplacian(gray_face, cv2.CV_64F).var()

# 4. Simpan ke database
self.faces_database[name].append(face_image)
```

### **File 2: deteksi_wajah.py (Pengenalan Wajah)**

#### **Fitur Utama:**
1. **Deteksi Wajah Real-time** - Dari video webcam
2. **Pengenalan Wajah** - Membandingkan dengan database
3. **Template Matching** - Menggunakan cv2.matchTemplate

#### **Cara Kerja:**
```python
# 1. Deteksi wajah dari frame
faces = self.face_cascade.detectMultiScale(gray)

# 2. Kenali wajah dari database
for name, faces in self.faces_database.items():
    for stored_face in faces:
        result = cv2.matchTemplate(face_resized, stored_face, cv2.TM_CCOEFF_NORMED)
        confidence = cv2.minMaxLoc(result)
```

---

## 📋 Langkah-langkah Pembuatan

### **Step 1: Setup Environment**

```bash
# 1. Install Python 3.7+
# Download dari python.org

# 2. Install OpenCV
pip install opencv-python

# 3. Install NumPy
pip install numpy

# 4. Verify instalasi
python -c "import cv2; print(cv2.__version__)"
```

### **Step 2: Buat File tambah_wajah.py**

#### **A. Import Library**
```python
import cv2
import time
import os
import pickle
import numpy as np
```

#### **B. Kelas TambahWajah**
```python
class TambahWajah:
    def __init__(self, face_name=""):
        # Load Haar Cascade
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Database wajah
        self.faces_database = {}
        self.load_database()
```

#### **C. Fungsi Deteksi Wajah**
```python
def detect_faces(self, frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = self.face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )
    return faces
```

#### **D. Fungsi Validasi Kualitas**
```python
def capture_face_sample(self, frame):
    # Ambil wajah pertama
    x, y, w, h = faces[0]
    face_roi = frame[y:y+h, x:x+w]
    
    # Cek blur dengan Laplacian
    gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    blur_score = cv2.Laplacian(gray_face, cv2.CV_64F).var()
    
    if blur_score > 50:  # Threshold
        # Wajah cukup jelas, simpan ke database
        return True
```

#### **E. Fungsi Simpan Database**
```python
def add_face_to_database(self, face_name, face_image):
    # Convert to grayscale
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    
    # Resize ke ukuran standar
    face_resized = cv2.resize(gray_face, (100, 100))
    
    # Simpan ke database
    if face_name not in self.faces_database:
        self.faces_database[face_name] = []
    
    self.faces_database[face_name].append(face_resized)
    
    # Simpan foto ke folder
    photo_path = f"foto_wajah/{face_name}_{len(self.faces_database[face_name])}.jpg"
    cv2.imwrite(photo_path, face_image)
```

#### **F. Fungsi Load/Save Database**
```python
def save_database(self):
    with open('database_wajah.pkl', 'wb') as f:
        pickle.dump(self.faces_database, f)

def load_database(self):
    if os.path.exists('database_wajah.pkl'):
        with open('database_wajah.pkl', 'rb') as f:
            self.faces_database = pickle.load(f)
```

### **Step 3: Buat File deteksi_wajah.py**

#### **A. Fungsi Pengenalan Wajah**
```python
def recognize_face(self, face_image):
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    face_resized = cv2.resize(gray_face, (100, 100))
    
    best_match = "Tidak Dikenal"
    best_confidence = 0
    
    # Bandingkan dengan database
    for name, faces in self.faces_database.items():
        for stored_face in faces:
            result = cv2.matchTemplate(face_resized, stored_face, cv2.TM_CCOEFF_NORMED)
            _, confidence, _, _ = cv2.minMaxLoc(result)
            
            if confidence > best_confidence:
                best_confidence = confidence
                best_match = name
    
    # Threshold untuk pengenalan
    if best_confidence > 0.6:
        return best_match, best_confidence * 100
    else:
        return "Tidak Dikenal", 0
```

---

## 🔍 Penjelasan Algoritma

### **1. Haar Cascade Face Detection**

**Apa itu Haar Cascade?**
- Algoritma machine learning untuk deteksi objek
- Menggunakan fitur Haar (kombinasi hitam-putih)
- Dilatih dengan ribuan gambar wajah positif dan negatif

**Parameter Penting:**
```python
faces = face_cascade.detectMultiScale(
    gray,                      # Input grayscale
    scaleFactor=1.1,           # Faktor skala (semakin kecil lebih akurat tapi lambat)
    minNeighbors=5,            # Jumlah neighbors minimum untuk deteksi
    minSize=(80, 80)           # Ukuran minimum wajah
)
```

### **2. Laplacian Blur Detection**

**Cara Kerja:**
```python
blur_score = cv2.Laplacian(gray_face, cv2.CV_64F).var()
```
- Laplacian menghitung turunan kedua dari gambar
- Gambar blur → varian rendah
- Gambar tajam → varian tinggi
- Threshold: > 50 = tajam, < 50 = blur

### **3. Template Matching**

**Cara Kerja:**
```python
result = cv2.matchTemplate(face_resized, stored_face, cv2.TM_CCOEFF_NORMED)
```
- Membandingkan template wajah dengan semua wajah di database
- `TM_CCOEFF_NORMED` = normalized correlation coefficient
- Hasil: 0.0 (tidak cocok) sampai 1.0 (sangat cocok)

---

## 🎨 Alur Kerja Aplikasi

### **Registrasi Wajah (tambah_wajah.py):**
```
1. User input nama → Start
2. Buka kamera → VideoCapture(0)
3. Loop frame:
   a. Deteksi wajah dari frame
   b. Tampilkan kotak di sekitar wajah
   c. User tekan SPACE
   d. Validasi kualitas wajah
   e. Simpan ke database & folder
   f. Ulangi sampai 5 foto
4. Simpan database → Selesai
```

### **Pengenalan Wajah (deteksi_wajah.py):**
```
1. Load database wajah
2. Buka kamera
3. Loop frame:
   a. Deteksi wajah dari frame
   b. Untuk setiap wajah:
      - Crop wajah
      - Resize ke (100, 100)
      - Compare dengan semua wajah di database
      - Cari confidence tertinggi
      - Tampilkan nama + confidence
4. Exit dengan 'q'
```

---

## 📊 Database Structure

### **Format Database (Pickle):**
```python
{
    "Nama1": [
        np.array([[pixel values], ...]),  # Wajah 1
        np.array([[pixel values], ...]),  # Wajah 2
        np.array([[pixel values], ...]),  # Wajah 3
        # ... 5 wajah total
    ],
    "Nama2": [
        # ... 5 wajah
    ]
}
```

### **Format File Foto:**
```
foto_wajah/
├── Nama1_1.jpg
├── Nama1_2.jpg
├── Nama1_3.jpg
├── Nama1_4.jpg
├── Nama1_5.jpg
├── Nama2_1.jpg
└── ...
```

---

## ⚙️ Customization

### **Ubah Jumlah Foto Registrasi:**
```python
# Di tambah_wajah.py, baris ~27
self.max_samples = 5  # Ubah ke 10 untuk lebih akurat
```

### **Ubah Threshold Blur:**
```python
# Di tambah_wajah.py, baris ~155
if blur_score > 50:  # Ubah ke 100 untuk lebih ketat
```

### **Ubah Threshold Pengenalan:**
```python
# Di deteksi_wajah.py, baris ~99
if best_confidence > 0.6:  # Ubah ke 0.7 untuk lebih ketat
```

### **Ubah Ukuran Wajah Database:**
```python
# Di tambah_wajah.py, baris ~67
face_resized = cv2.resize(gray_face, (100, 100))  # Ubah ke (150, 150)
```

---

## 🐛 Troubleshooting

### **Problem 1: Deteksi wajah tidak akurat**
**Solusi:**
- Ubah `minSize` lebih kecil: `(50, 50)`
- Kurangi `minNeighbors`: `3`

### **Problem 2: Pengenalan salah nama**
**Solusi:**
- Tambah jumlah foto registrasi: `max_samples = 10`
- Naikkan threshold: `confidence > 0.7`
- Ambil foto dengan berbagai sudut

### **Problem 3: Error kamera**
**Solusi:**
- Pastikan kamera tidak digunakan aplikasi lain
- Coba ganti index: `VideoCapture(1)` atau `VideoCapture(2)`

---

## 🚀 Fitur Lanjutan yang Bisa Ditambahkan

1. **Deteksi Multi-angle**
   - Gunakan `haarcascade_profileface.xml`
   - Deteksi dari samping

2. **Face Landmarks**
   - Gunakan dlib atau MediaPipe
   - Deteksi mata, hidung, mulut

3. **Deep Learning**
   - Gunakan TensorFlow/PyTorch
   - Model: FaceNet, ArcFace
   - Akurasi lebih tinggi

4. **Realtime Recognition**
   - Track wajah antar frame
   - Smooth confidence score

5. **Cloud Storage**
   - Upload foto ke cloud
   - Sync database antar device

---

## 📚 Referensi

- **OpenCV Documentation:** https://docs.opencv.org/
- **Haar Cascade:** https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html
- **Template Matching:** https://docs.opencv.org/4.x/d4/dc6/tutorial_py_template_matching.html

---

## ✅ Checklist Pembuatan

- [x] Setup Python environment
- [x] Install OpenCV
- [x] Buat file tambah_wajah.py
- [x] Buat file deteksi_wajah.py
- [x] Implementasi Haar Cascade
- [x] Implementasi pengenalan wajah
- [x] Test dengan webcam
- [x] Selesai!

---

**Selamat! Anda sudah memahami cara membuat aplikasi Face Recognition dari awal! 🎉**
