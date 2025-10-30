import cv2
import time
import os
import pickle
import numpy as np

class TambahWajah:
    def __init__(self, face_name=""):
        # Inisialisasi OpenCV face detector - multiple angles
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Profile face cascades untuk deteksi dari samping
        try:
            self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
            print("✅ Profile face detector dimuat")
        except:
            self.profile_cascade = None
            print("⚠️  Profile face detector tidak tersedia")
        
        # Eye cascade untuk deteksi mata (untuk validasi wajah)
        try:
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            print("✅ Eye detector dimuat")
        except:
            self.eye_cascade = None
            print("⚠️  Eye detector tidak tersedia")
        
        # LBPH Face Recognizer (opsional, tidak wajib untuk tambah wajah)
        self.face_recognizer = None
        try:
            if hasattr(cv2, 'face') and hasattr(cv2.face, 'LBPHFaceRecognizer_create'):
                self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
                print("✅ LBPH Face Recognizer aktif (tambah_wajah)")
            else:
                print("⚠️  LBPH tidak tersedia (tambah_wajah). Lanjut tanpa LBPH")
        except Exception:
            print("⚠️  Gagal inisialisasi LBPH (tambah_wajah). Lanjut tanpa LBPH")
        
        # Database wajah
        self.faces_database = {}
        self.face_labels = {}
        self.label_counter = 0
        
        # Load database jika ada
        self.load_database()
        
        # Variabel untuk menambah wajah
        self.adding_face = bool(face_name)
        self.face_name = face_name
        self.sample_count = 0
        self.max_samples = 8  # Ambil 8 foto wajah untuk akurasi lebih baik
        self.last_capture_time = 0
        self.capture_interval = 0.5  # Delay 0.5 detik antar foto
        self.auto_capture = True  # Auto-capture berdasarkan kualitas
        
        # Folder untuk menyimpan foto
        self.photos_folder = "foto_wajah"
        if not os.path.exists(self.photos_folder):
            os.makedirs(self.photos_folder)
    
    def load_database(self):
        """Load database wajah dari file"""
        try:
            if os.path.exists('database_wajah.pkl'):
                with open('database_wajah.pkl', 'rb') as f:
                    self.faces_database = pickle.load(f)
                print(f"✅ Database wajah dimuat: {len(self.faces_database)} wajah tersimpan")
        except Exception as e:
            print(f"❌ Error loading database: {e}")
    
    def save_database(self):
        """Simpan database wajah ke file dan latih model (jika tersedia)"""
        try:
            with open('database_wajah.pkl', 'wb') as f:
                pickle.dump(self.faces_database, f)
            print("✅ Database wajah disimpan")

            # Latih dan simpan model LBPH jika tersedia
            if self.face_recognizer is not None and len(self.faces_database) > 0:
                self.train_face_recognizer()
                try:
                    self.face_recognizer.write('face_recognizer_model.yml')
                    with open('face_labels.pkl', 'wb') as f:
                        pickle.dump(self.face_labels, f)
                    print("✅ Model pengenalan disimpan")
                except Exception as _e:
                    print("⚠️  Gagal menyimpan model pengenalan (opsional)")
        except Exception as e:
            print(f"❌ Error saving database: {e}")

    def train_face_recognizer(self):
        """Latih LBPH Face Recognizer dengan data saat ini"""
        try:
            if self.face_recognizer is None or len(self.faces_database) == 0:
                return
            faces = []
            labels = []
            label_id = 0
            name_to_id = {}
            self.face_labels = {}
            for name in self.faces_database.keys():
                if name not in name_to_id:
                    name_to_id[name] = label_id
                    self.face_labels[label_id] = name
                    label_id += 1
            for name, face_images in self.faces_database.items():
                for face_img in face_images:
                    faces.append(face_img)
                    labels.append(name_to_id[name])
            if len(faces) > 0:
                self.face_recognizer.train(faces, np.array(labels))
                print(f"✅ Model dilatih dengan {len(faces)} sampel")
        except Exception as e:
            print(f"⚠️  Gagal melatih model: {e}")
    
    def preprocess_face(self, face_image):
        """Preprocess wajah untuk hasil yang lebih baik"""
        try:
            # Konversi ke grayscale
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # Histogram equalization untuk meningkatkan kontras
            gray = cv2.equalizeHist(gray)
            
            # Gaussian blur untuk mengurangi noise
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            
            # Resize ke ukuran standar
            face_resized = cv2.resize(gray, (100, 100))
            
            return face_resized
        except Exception as e:
            print(f"❌ Error preprocessing face: {e}")
            return None
    
    def calculate_face_quality(self, face_image):
        """Hitung kualitas wajah (blur, pencahayaan, pose)"""
        try:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            
            # 1. Blur detection menggunakan Laplacian variance
            blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # 2. Brightness detection
            brightness = np.mean(gray)
            
            # 3. Contrast detection
            contrast = np.std(gray)
            
            # 4. Face size validation
            face_area = gray.shape[0] * gray.shape[1]
            
            # Scoring system
            quality_score = 0
            
            # Blur score (0-30)
            if blur_score > 100:
                quality_score += 30
            elif blur_score > 50:
                quality_score += 20
            elif blur_score > 20:
                quality_score += 10
            
            # Brightness score (0-30)
            if 80 <= brightness <= 180:
                quality_score += 30
            elif 60 <= brightness <= 200:
                quality_score += 20
            elif 40 <= brightness <= 220:
                quality_score += 10
            
            # Contrast score (0-20)
            if contrast > 30:
                quality_score += 20
            elif contrast > 20:
                quality_score += 15
            elif contrast > 10:
                quality_score += 10
            
            # Face size score (0-20)
            if face_area > 10000:
                quality_score += 20
            elif face_area > 5000:
                quality_score += 15
            elif face_area > 2500:
                quality_score += 10
            
            return min(quality_score, 100), {
                'blur': blur_score,
                'brightness': brightness,
                'contrast': contrast,
                'area': face_area
            }
            
        except Exception as e:
            print(f"❌ Error calculating face quality: {e}")
            return 0, {}
    
    def add_face_to_database(self, face_name, face_image):
        """Tambahkan wajah ke database dengan validasi kualitas"""
        try:
            # Preprocess wajah
            processed_face = self.preprocess_face(face_image)
            if processed_face is None:
                return False
            
            # Hitung kualitas wajah
            quality_score, quality_info = self.calculate_face_quality(face_image)
            
            # Validasi kualitas minimum
            if quality_score < 40:
                print(f"⚠️  Kualitas wajah terlalu rendah: {quality_score:.0f}%")
                print(f"   Blur: {quality_info.get('blur', 0):.1f}, Brightness: {quality_info.get('brightness', 0):.1f}")
                return False
            
            # Tambahkan ke database
            if face_name not in self.faces_database:
                self.faces_database[face_name] = []
            
            self.faces_database[face_name].append(processed_face)
            
            # Simpan foto asli ke folder
            photo_path = os.path.join(self.photos_folder, f"{face_name}_{len(self.faces_database[face_name])}.jpg")
            cv2.imwrite(photo_path, face_image)
            
            print(f"✅ Kualitas wajah: {quality_score:.0f}% (Blur: {quality_info.get('blur', 0):.1f})")
            return True
        except Exception as e:
            print(f"❌ Error adding face: {e}")
            return False
    
    def detect_faces(self, frame):
        """Deteksi wajah menggunakan OpenCV - multiple angles (samping, atas, depan)"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        all_faces = []
        
        # 1. Deteksi wajah frontal (depan)
        faces_frontal = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(80, 80)
        )
        if len(faces_frontal) > 0:
            all_faces.extend(faces_frontal)
        
        # 2. Deteksi wajah profile dari samping kanan
        if self.profile_cascade is not None:
            profile_right = self.profile_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(80, 80)
            )
            if len(profile_right) > 0:
                all_faces.extend(profile_right)
        
        # 3. Deteksi wajah profile dari samping kiri (flip gambar)
        if self.profile_cascade is not None:
            gray_flipped = cv2.flip(gray, 1)
            profile_left = self.profile_cascade.detectMultiScale(
                gray_flipped,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(80, 80)
            )
            # Convert koordinat kembali karena gambar di-flip
            if len(profile_left) > 0:
                h, w = gray.shape
                for (x, y, w_f, h_f) in profile_left:
                    x_original = w - x - w_f
                    all_faces.append([x_original, y, w_f, h_f])
        
        # 4. Deteksi dengan rotasi kecil untuk sudut atas/bawah
        for angle in [-15, -10, 10, 15]:  # Rotasi ±10-15 derajat
            M = cv2.getRotationMatrix2D((gray.shape[1]//2, gray.shape[0]//2), angle, 1.0)
            rotated = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]))
            rotated_faces = self.face_cascade.detectMultiScale(
                rotated,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(80, 80)
            )
            if len(rotated_faces) > 0:
                # Convert koordinat kembali (rotasi balik)
                for (x, y, w_f, h_f) in rotated_faces:
                    M_inv = cv2.getRotationMatrix2D((gray.shape[1]//2, gray.shape[0]//2), -angle, 1.0)
                    center = np.array([x + w_f//2, y + h_f//2, 1])
                    center_original = M_inv @ center
                    x_original = int(center_original[0] - w_f//2)
                    y_original = int(center_original[1] - h_f//2)
                    if x_original >= 0 and y_original >= 0:
                        all_faces.append([x_original, y_original, w_f, h_f])
        
        # Gabungkan dan hilangkan duplikat
        faces = np.array([])
        if len(all_faces) > 0:
            # Hilangkan duplikat berdasarkan overlap
            unique_faces = []
            for face in all_faces:
                is_duplicate = False
                for unique in unique_faces:
                    # Hitung overlap
                    overlap_x = max(0, min(face[0] + face[2], unique[0] + unique[2]) - max(face[0], unique[0]))
                    overlap_y = max(0, min(face[1] + face[3], unique[1] + unique[3]) - max(face[1], unique[1]))
                    overlap_area = overlap_x * overlap_y
                    face_area = face[2] * face[3]
                    unique_area = unique[2] * unique[3]
                    if overlap_area > 0.3 * min(face_area, unique_area):
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_faces.append(face)
            
            if unique_faces:
                faces = np.array(unique_faces, dtype=np.int32)
        
        face_count = 0
        
        if len(faces) > 0 and faces.ndim == 2 and faces.shape[1] == 4:
            for face in faces:
                x, y, w, h = face.astype(int)
                
                if self.adding_face:
                    # Gambar kotak biru di sekitar wajah
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 3)
                    
                    # Tampilkan progress
                    progress_text = f'{self.face_name} ({self.sample_count}/{self.max_samples})'
                    cv2.putText(frame, progress_text, (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                    
                    # Tampilkan status
                    status_text = 'Tekan SPACE untuk ambil foto'
                    cv2.putText(frame, status_text, (x, y+h+25), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    
                    # Gambar kotak hijau untuk area yang akan diambil
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                else:
                    # Gambar kotak hijau normal
                    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(frame, 'Wajah Terdeteksi', (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                face_count += 1
        
        return face_count
    
    def capture_face_sample(self, frame):
        """Ambil sample wajah untuk database dengan validasi kualitas yang lebih baik"""
        if not self.adding_face or self.sample_count >= self.max_samples:
            return
        
        # Gunakan deteksi wajah yang lebih pintar
        faces = self.detect_faces_advanced(frame)
        
        if len(faces) > 0 and faces.ndim == 2 and faces.shape[1] == 4:
            x, y, w, h = faces[0].astype(int)  # Ambil wajah pertama
            face_roi = frame[y:y+h, x:x+w]
            
            # Validasi wajah dengan deteksi mata
            has_eyes = self.has_eyes(face_roi)
            if not has_eyes:
                print("⚠️  Mata tidak terdeteksi, pastikan wajah menghadap kamera")
                return False
            
            # Hitung kualitas wajah
            quality_score, quality_info = self.calculate_face_quality(face_roi)
            
            # Threshold kualitas yang lebih ketat
            if quality_score >= 50:  # Threshold kualitas lebih tinggi
                if self.add_face_to_database(self.face_name, face_roi):
                    self.sample_count += 1
                    progress = (self.sample_count / self.max_samples) * 100
                    print(f"📸 Foto {self.sample_count}/{self.max_samples} berhasil diambil! ({progress:.0f}%)")
                    print(f"   Kualitas: {quality_score:.0f}% | Blur: {quality_info.get('blur', 0):.1f}")
                    
                    if self.sample_count >= self.max_samples:
                        self.adding_face = False
                        self.save_database()
                        print("\n" + "="*60)
                        print("🎉 WAJAH BERHASIL DIDAFTARKAN!")
                        print("="*60)
                        print(f"✅ Nama: {self.face_name}")
                        print(f"📸 Jumlah foto: {self.max_samples}")
                        print(f"📁 Folder: {self.photos_folder}/")
                        print("="*60)
                        return True
                    return True  # Berhasil ambil foto tapi belum selesai
            else:
                print(f"⚠️  Kualitas wajah terlalu rendah: {quality_score:.0f}%")
                print(f"   Blur: {quality_info.get('blur', 0):.1f}, Brightness: {quality_info.get('brightness', 0):.1f}")
                print("   Posisikan wajah lebih stabil dan pastikan pencahayaan cukup")
        else:
            print("⚠️  Wajah tidak terdeteksi")
        
        return False
    
    def detect_faces_advanced(self, frame):
        """Deteksi wajah yang lebih pintar dengan multiple cascades dan preprocessing"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        all_faces = []
        
        # 1. Histogram equalization untuk meningkatkan kontras
        gray_eq = cv2.equalizeHist(gray)
        
        # 2. Deteksi wajah frontal dengan parameter yang dioptimalkan
        faces_frontal = self.face_cascade.detectMultiScale(
            gray_eq,
            scaleFactor=1.05,  # Lebih sensitif
            minNeighbors=3,    # Lebih toleran
            minSize=(50, 50),  # Ukuran minimum yang lebih besar
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        if len(faces_frontal) > 0:
            all_faces.extend(faces_frontal)
        
        # 3. Deteksi wajah profile dari samping kanan
        if self.profile_cascade is not None:
            profile_right = self.profile_cascade.detectMultiScale(
                gray_eq,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(50, 50)
            )
            if len(profile_right) > 0:
                all_faces.extend(profile_right)
        
        # 4. Deteksi wajah profile dari samping kiri (flip gambar)
        if self.profile_cascade is not None:
            gray_flipped = cv2.flip(gray_eq, 1)
            profile_left = self.profile_cascade.detectMultiScale(
                gray_flipped,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(50, 50)
            )
            # Convert koordinat kembali karena gambar di-flip
            if len(profile_left) > 0:
                h, w = gray.shape
                for (x, y, w_f, h_f) in profile_left:
                    x_original = w - x - w_f
                    all_faces.append([x_original, y, w_f, h_f])
        
        # 5. Deteksi dengan rotasi kecil untuk sudut atas/bawah
        for angle in [-15, -10, 10, 15]:  # Rotasi ±10-15 derajat
            M = cv2.getRotationMatrix2D((gray.shape[1]//2, gray.shape[0]//2), angle, 1.0)
            rotated = cv2.warpAffine(gray_eq, M, (gray.shape[1], gray.shape[0]))
            rotated_faces = self.face_cascade.detectMultiScale(
                rotated,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(50, 50)
            )
            if len(rotated_faces) > 0:
                # Convert koordinat kembali (rotasi balik)
                for (x, y, w_f, h_f) in rotated_faces:
                    M_inv = cv2.getRotationMatrix2D((gray.shape[1]//2, gray.shape[0]//2), -angle, 1.0)
                    center = np.array([x + w_f//2, y + h_f//2, 1])
                    center_original = M_inv @ center
                    x_original = int(center_original[0] - w_f//2)
                    y_original = int(center_original[1] - h_f//2)
                    if x_original >= 0 and y_original >= 0:
                        all_faces.append([x_original, y_original, w_f, h_f])
        
        # 6. Hilangkan duplikat berdasarkan overlap
        faces = np.array([])
        if len(all_faces) > 0:
            unique_faces = []
            for face in all_faces:
                is_duplicate = False
                for unique in unique_faces:
                    # Hitung overlap
                    overlap_x = max(0, min(face[0] + face[2], unique[0] + unique[2]) - max(face[0], unique[0]))
                    overlap_y = max(0, min(face[1] + face[3], unique[1] + unique[3]) - max(face[1], unique[1]))
                    overlap_area = overlap_x * overlap_y
                    face_area = face[2] * face[3]
                    unique_area = unique[2] * unique[3]
                    if overlap_area > 0.3 * min(face_area, unique_area):
                        is_duplicate = True
                        break
                if not is_duplicate:
                    unique_faces.append(face)
            
            if unique_faces:
                faces = np.array(unique_faces, dtype=np.int32)
        
        return faces
    
    def has_eyes(self, face_roi):
        """Cek apakah wajah memiliki mata (validasi wajah yang baik)"""
        if self.eye_cascade is None:
            return True  # Jika tidak ada eye cascade, skip validasi
        
        try:
            gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
            eyes = self.eye_cascade.detectMultiScale(gray_face, minNeighbors=3, minSize=(15, 15))
            return len(eyes) >= 1  # Minimal 1 mata terdeteksi
        except:
            return True
    
    def process_frame(self, frame):
        """Proses frame (tampilan minimal)"""
        face_count = self.detect_faces(frame)
        if self.adding_face:
            cv2.putText(frame, f'{self.face_name}  {self.sample_count}/{self.max_samples}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return frame
    
    def run(self):
        """Jalankan aplikasi tambah wajah"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Tidak dapat membuka kamera")
            return
        
        # Set resolusi kamera untuk hasil yang lebih baik
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        # Tunggu sebentar agar kamera siap
        print("📷 Membuka kamera...")
        time.sleep(1)
        
        # Buat named window sebelum loop untuk memastikan jendela muncul
        window_name = 'Daftarkan Wajah'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
        
        if self.adding_face:
            print(f"✅ Mendaftarkan wajah: {self.face_name}")
            print("📷 Posisikan wajah di depan kamera")
            print("💡 Tekan SPACE untuk mengambil foto secara manual")
            print(f"📸 Ambil {self.max_samples} foto wajah")
        else:
            print("👀 Mode monitoring aktif")
        
        print("\n📋 Kontrol:")
        print("   • SPACE - Ambil foto manual")
        print("   • 'l' - Tampilkan daftar wajah terdaftar")
        print("   • 'q' - Keluar dari aplikasi")
        print("\n🖼️  Jendela kamera akan muncul dalam beberapa detik...")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Tidak dapat membaca frame dari kamera")
                break
            
            # Tunggu beberapa frame pertama agar jendela benar-benar muncul
            if frame_count < 5:
                frame_count += 1
                time.sleep(0.1)
            
            # Flip frame horizontal untuk mirror effect
            frame = cv2.flip(frame, 1)
            
            # Proses frame
            processed_frame = self.process_frame(frame)
            
            # Tampilkan frame
            cv2.imshow(window_name, processed_frame)
            
            # Pastikan jendela muncul di depan (untuk Windows)
            try:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
            except:
                pass
            
            # Auto-capture berdasarkan kualitas (opsional)
            now = time.time()
            if self.adding_face and self.auto_capture and (now - self.last_capture_time) >= self.capture_interval:
                self.capture_face_sample(frame)
                self.last_capture_time = now

            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):  # SPACE to capture (manual)
                if self.adding_face:
                    if self.capture_face_sample(frame):
                        if self.sample_count >= self.max_samples:
                            print("\n✅ Semua foto berhasil diambil!")
                            print("💡 Tekan 'q' untuk keluar")
                        else:
                            time.sleep(0.2)
            elif key == ord('l'):  # List faces
                self.list_faces()
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Aplikasi ditutup!")
    
    def list_faces(self):
        """Tampilkan daftar nama wajah di database"""
        if not self.faces_database:
            print("\n📝 Database wajah kosong")
            return
        
        print("\n📋 DAFTAR WAJAH TERDAFTAR:")
        print("=" * 40)
        for i, (name, faces) in enumerate(self.faces_database.items(), 1):
            print(f"{i:2d}. {name} ({len(faces)} sample)")
        print("=" * 40)

def main():
    """Fungsi utama"""
    try:
        print("🚀 Aplikasi Daftarkan Wajah")
        print("="*50)
        print("📝 Cara Menggunakan:")
        print("   1. Masukkan nama wajah")
        print("   2. Posisikan wajah di depan kamera")
        print("   3. Tekan SPACE untuk ambil foto")
        print("   4. Ulangi sampai 5 foto terkumpul")
        print("="*50)
        
        # Input nama wajah di terminal
        face_name = input("\nMasukkan nama wajah: ").strip()
        
        if not face_name:
            print("❌ Nama tidak boleh kosong!")
            return
        
        # Jalankan aplikasi dengan nama wajah
        app = TambahWajah(face_name=face_name)
        app.run()
        
    except KeyboardInterrupt:
        print("\n👋 Aplikasi dihentikan oleh user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
