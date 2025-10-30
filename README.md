# Aplikasi Deteksi dan Pengenalan Wajah

Aplikasi deteksi dan pengenalan wajah menggunakan OpenCV dengan sistem registrasi wajah manual dan pengenalan otomatis.

## 📁 File Aplikasi

- **`deteksi_wajah.py`** - Aplikasi utama untuk deteksi dan pengenalan wajah
- **`tambah_wajah.py`** - Aplikasi untuk mendaftarkan wajah baru ke database

## 🎯 Fitur

- ✅ Deteksi wajah real-time dengan webcam
- ✅ Registrasi wajah baru ke database
- ✅ Pengenalan wajah dari database
- ✅ Simpan foto wajah ke folder
- ✅ Daftar nama wajah yang terdaftar
- ✅ Interface yang user-friendly
- ✅ Penyimpanan database wajah

## 🚀 Instalasi

1. Install Python 3.7+
2. Install dependencies:
```bash
pip install opencv-python
pip install pyttsx3
pip install numpy
```

## 📖 Cara Menggunakan

### 1. **Daftarkan Wajah Baru**
```bash
python tambah_wajah.py
```

**Langkah-langkah:**
1. Jalankan aplikasi
2. Masukkan nama wajah di terminal (contoh: "Bima", "Sari", "Ahmad")
3. Posisikan wajah di depan kamera
4. Foto akan otomatis diambil jika wajah stabil selama 2 detik (5 foto wajib)
5. Atau tekan **SPACE** untuk mengambil foto secara manual
6. Tunggu sampai 5 foto terkumpul

**Kontrol:**
- **'l'** - Tampilkan daftar wajah terdaftar
- **'q'** - Keluar dari aplikasi
- **SPACE** - Ambil foto wajah secara manual

**Catatan:**
- Ambil foto dengan kondisi wajah yang jelas
- Hindari wajah yang terlalu blur
- Posisikan wajah lurus ke kamera

### 2. **Deteksi & Pengenalan Wajah**
```bash
python deteksi_wajah.py
```

**Fitur:**
- Deteksi wajah real-time
- Pengenalan wajah dari database
- Menampilkan nama dan confidence score

**Kontrol:**
- **'q'** - Keluar dari aplikasi
- **'l'** - Tampilkan daftar wajah
- **'s'** - Simpan database

## 🗂️ Database dan File

- **Database wajah:** `database_wajah.pkl`
- **Foto wajah:** Folder `foto_wajah/`
- **Format foto:** `nama_wajah_1.jpg`, `nama_wajah_2.jpg`, dst.

## 📋 Daftar Wajah

Gunakan tombol **'l'** di kedua aplikasi untuk melihat daftar wajah yang terdaftar:
- Nomor urut
- Nama wajah
- Jumlah sample yang tersimpan

## 🎯 Workflow Lengkap

### Daftarkan Wajah:
```bash
python tambah_wajah.py
```
→ Masukkan nama di terminal → Posisikan wajah → Auto capture atau tekan **SPACE** (ulangi sampai 5 foto)

### Deteksi Wajah:
```bash
python deteksi_wajah.py
```
→ Wajah akan dikenali dan menampilkan nama

## ⚙️ Requirements

- Python 3.7+
- OpenCV
- pyttsx3
- NumPy

## 🔧 Troubleshooting

### Error TTS
Jika mengalami masalah dengan Text-to-Speech, Anda bisa skip tanpa masalah.

### Error Kamera
Pastikan kamera tidak digunakan oleh aplikasi lain.

### Error Database
Jika database corrupt, hapus file `database_wajah.pkl` untuk memulai database baru.

## 💡 Tips Penggunaan

1. **Pencahayaan yang baik** - Pastikan wajah terlihat jelas
2. **Posisi wajah** - Hadapkan wajah lurus ke kamera
3. **Ekspresi netral** - Gunakan ekspresi netral saat daftar
4. **Bervariasi** - Ambil foto dengan sedikit perbedaan sudut
5. **Jangan blur** - Pastikan wajah tidak blur saat ambil foto

## 📄 Lisensi

MIT License