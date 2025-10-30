import cv2
import time
import os
import pickle
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import joblib

class DeteksiWajah:
    def __init__(self):
        # Inisialisasi OpenCV face detector - multiple angles
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Profile face cascades untuk deteksi dari samping
        try:
            self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
            print("✅ Profile face detector dimuat")
        except:
            self.profile_cascade = None
            print("⚠️  Profile face detector tidak tersedia")
        
        # Muat beberapa frontal cascades untuk meningkatkan recall
        self.extra_frontal_cascades = []
        try:
            alt2 = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml')
            if not alt2.empty():
                self.extra_frontal_cascades.append(alt2)
        except Exception:
            pass
        try:
            alt_tree = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_alt_tree.xml')
            if not alt_tree.empty():
                self.extra_frontal_cascades.append(alt_tree)
        except Exception:
            pass
        try:
            lbp = cv2.CascadeClassifier(cv2.data.haarcascades + 'lbpcascade_frontalface.xml')
            if not lbp.empty():
                self.extra_frontal_cascades.append(lbp)
        except Exception:
            pass

        # Eye cascade untuk validasi wajah
        try:
            self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
            print("✅ Eye detector dimuat")
        except:
            self.eye_cascade = None
            print("⚠️  Eye detector tidak tersedia")
        
        # LBPH Face Recognizer untuk pengenalan yang lebih akurat (opsional)
        self.face_recognizer = None
        try:
            if hasattr(cv2, 'face') and hasattr(cv2.face, 'LBPHFaceRecognizer_create'):
                self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
                print("✅ LBPH Face Recognizer aktif")
            else:
                print("⚠️  LBPH Face Recognizer tidak tersedia. Menggunakan fallback template matching")
        except Exception as _e:
            print("⚠️  Gagal inisialisasi LBPH. Menggunakan fallback template matching")
        
        # Database wajah
        self.faces_database = {}
        self.face_labels = {}
        self.label_counter = 0
        
        # Face tracking variables
        self.trackers = []
        self.tracked_faces = {}
        self.tracking_enabled = True
        
        # Load database jika ada
        self.load_database()
        
        # Folder untuk menyimpan foto
        self.photos_folder = "foto_wajah"
        if not os.path.exists(self.photos_folder):
            os.makedirs(self.photos_folder)
    
    def setup_tts(self):
        """Setup Text-to-Speech engine untuk bahasa Indonesia"""
        voices = self.tts_engine.getProperty('voices')
        
        # Cari voice yang mendukung bahasa Indonesia
        for voice in voices:
            if 'indonesia' in voice.name.lower() or 'id' in voice.id.lower():
                self.tts_engine.setProperty('voice', voice.id)
                break
        
        # Set kecepatan dan volume
        self.tts_engine.setProperty('rate', 150)
        self.tts_engine.setProperty('volume', 0.8)
    
    def speak(self, text):
        """Fungsi TTS dinonaktifkan"""
        pass  # TTS dinonaktifkan
    
    def load_database(self):
        """Load database wajah dari file"""
        try:
            if os.path.exists('database_wajah.pkl'):
                with open('database_wajah.pkl', 'rb') as f:
                    self.faces_database = pickle.load(f)
                print(f"✅ Database wajah dimuat: {len(self.faces_database)} wajah tersimpan")
                
                # Load face recognizer model jika ada
                if self.face_recognizer is not None and os.path.exists('face_recognizer_model.yml'):
                    self.face_recognizer.read('face_recognizer_model.yml')
                    print("✅ Face recognizer model dimuat")
                
                # Load face labels jika ada
                if os.path.exists('face_labels.pkl'):
                    with open('face_labels.pkl', 'rb') as f:
                        self.face_labels = pickle.load(f)
                    print(f"✅ Face labels dimuat: {len(self.face_labels)} labels")
                    
        except Exception as e:
            print(f"❌ Error loading database: {e}")
    
    def save_database(self):
        """Simpan database wajah ke file"""
        try:
            with open('database_wajah.pkl', 'wb') as f:
                pickle.dump(self.faces_database, f)
            print("✅ Database wajah disimpan")
            
            # Save face recognizer model
            if self.face_recognizer is not None and len(self.faces_database) > 0:
                self.train_face_recognizer()
                self.face_recognizer.write('face_recognizer_model.yml')
                print("✅ Face recognizer model disimpan")
                
        except Exception as e:
            print(f"❌ Error saving database: {e}")
    
    def train_face_recognizer(self):
        """Train LBPH face recognizer dengan data yang ada"""
        try:
            if len(self.faces_database) == 0 or self.face_recognizer is None:
                return
                
            faces = []
            labels = []
            label_id = 0
            
            # Buat mapping nama ke label ID
            name_to_id = {}
            for name in self.faces_database.keys():
                if name not in name_to_id:
                    name_to_id[name] = label_id
                    self.face_labels[label_id] = name
                    label_id += 1
            
            # Siapkan data training
            for name, face_images in self.faces_database.items():
                for face_img in face_images:
                    faces.append(face_img)
                    labels.append(name_to_id[name])
            
            if len(faces) > 0:
                self.face_recognizer.train(faces, np.array(labels))
                print(f"✅ Face recognizer trained dengan {len(faces)} samples")
                
        except Exception as e:
            print(f"❌ Error training face recognizer: {e}")
    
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
            
            # Blur score (0-100)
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
    
    def recognize_face(self, face_image):
        """Kenali wajah menggunakan LBPH Face Recognizer"""
        try:
            if len(self.faces_database) == 0 or len(self.face_labels) == 0:
                return "Tidak Dikenal", 0, 0
            
            # Preprocess wajah
            processed_face = self.preprocess_face(face_image)
            if processed_face is None:
                return "Tidak Dikenal", 0, 0
            
            # Hitung kualitas wajah
            quality_score, quality_info = self.calculate_face_quality(face_image)
            
            # Jika kualitas terlalu rendah, return tidak dikenali
            if quality_score < 30:
                return "Kualitas Rendah", 0, quality_score
            
            # Gunakan LBPH Face Recognizer
            if self.face_recognizer is not None:
                try:
                    label, confidence = self.face_recognizer.predict(processed_face)
                    # Convert confidence (lower is better untuk LBPH)
                    confidence_percent = max(0, 100 - confidence)
                    if confidence_percent > 60 and label in self.face_labels:
                        return self.face_labels[label], confidence_percent, quality_score
                    else:
                        return "Tidak Dikenal", confidence_percent, quality_score
                except Exception:
                    pass
            # Fallback ke template matching jika LBPH tidak tersedia atau gagal
            return self.recognize_face_fallback(processed_face, quality_score)
                
        except Exception as e:
            print(f"❌ Error recognizing face: {e}")
            return "Tidak Dikenal", 0, 0
    
    def recognize_face_fallback(self, processed_face, quality_score):
        """Fallback recognition menggunakan template matching"""
        try:
            best_match = "Tidak Dikenal"
            best_confidence = 0
            
            # Bandingkan dengan semua wajah di database
            for name, faces in self.faces_database.items():
                for stored_face in faces:
                    result = cv2.matchTemplate(processed_face, stored_face, cv2.TM_CCOEFF_NORMED)
                    _, confidence, _, _ = cv2.minMaxLoc(result)
                    
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match = name
            
            # Threshold untuk pengenalan
            if best_confidence > 0.6:
                return best_match, best_confidence * 100, quality_score
            else:
                return "Tidak Dikenal", best_confidence * 100, quality_score
                
        except Exception as e:
            print(f"❌ Error in fallback recognition: {e}")
            return "Tidak Dikenal", 0, quality_score
    
    def detect_faces_advanced(self, frame):
        """Deteksi wajah yang lebih pintar dengan multiple cascades dan preprocessing"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        all_faces = []

        # 1. CLAHE (kontras lokal) untuk kondisi cahaya beragam
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_eq = clahe.apply(gray)
        except Exception:
            gray_eq = cv2.equalizeHist(gray)
        
        # 2. Deteksi wajah frontal dengan beberapa cascade (untuk recall lebih baik)
        base_params = dict(scaleFactor=1.05, minNeighbors=3, minSize=(50, 50), flags=cv2.CASCADE_SCALE_IMAGE)
        faces_frontal = self.face_cascade.detectMultiScale(gray_eq, **base_params)
        if len(faces_frontal) > 0:
            all_faces.extend(faces_frontal)
        # Tambahan cascades
        if self.extra_frontal_cascades:
            for casc in self.extra_frontal_cascades:
                try:
                    faces_extra = casc.detectMultiScale(gray_eq, **base_params)
                    if len(faces_extra) > 0:
                        all_faces.extend(faces_extra)
                except Exception:
                    continue
        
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
        
        # 6. Non-Maximum Suppression (IoU) agar kotak lebih bersih
        faces = np.array([])
        if len(all_faces) > 0:
            boxes = np.array(all_faces, dtype=np.float32)
            keep = self._nms_iou(boxes, iou_threshold=0.35)
            if len(keep) > 0:
                faces = boxes[keep].astype(np.int32)
        
        return faces

    @staticmethod
    def _nms_iou(boxes: np.ndarray, iou_threshold: float = 0.35) -> list:
        """NMS sederhana berbasis IoU untuk kotak [x, y, w, h]. Return indeks yang dipertahankan."""
        if boxes.size == 0:
            return []
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        w = boxes[:, 2]
        h = boxes[:, 3]
        x2 = x1 + w
        y2 = y1 + h
        areas = w * h
        order = areas.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter_w = np.maximum(0.0, xx2 - xx1)
            inter_h = np.maximum(0.0, yy2 - yy1)
            inter = inter_w * inter_h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        return keep
    
    def detect_faces(self, frame):
        """Deteksi wajah menggunakan algoritma yang lebih pintar"""
        faces = self.detect_faces_advanced(frame)
        
        face_count = 0
        if len(faces) > 0 and faces.ndim == 2 and faces.shape[1] == 4:
            for face in faces:
                x, y, w, h = face.astype(int)
                face_roi = frame[y:y+h, x:x+w]
                name, confidence, _quality = self.recognize_face(face_roi)

                # Warna: hijau jika dikenali dengan baik, merah jika tidak dikenal
                color = (0, 255, 0) if name != "Tidak Dikenal" and name != "Kualitas Rendah" else (0, 0, 255)

                # Kotak wajah
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

                # Teks nama di atas kepala
                label = name if name else "Tidak Dikenal"
                text_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                text_w, text_h = text_size
                text_x = max(0, x)
                text_y = max(0, y - 10)
                # Background tipis untuk keterbacaan
                cv2.rectangle(frame, (text_x, text_y - text_h - 4), (text_x + text_w + 6, text_y + 2), (0, 0, 0), -1)
                cv2.putText(frame, label, (text_x + 3, text_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

                face_count += 1
        
        return face_count
    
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
        """Proses frame untuk deteksi wajah (tampilan bersih tanpa teks)"""
        self.detect_faces(frame)
        return frame
    
    def run(self):
        """Jalankan aplikasi deteksi wajah"""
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
        window_name = 'Deteksi Wajah'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
        
        print("🚀 Aplikasi Deteksi Wajah dimulai!")
        print("👤 Fitur deteksi wajah aktif")
        print("\n📋 Kontrol:")
        print("   • 'q' - Keluar dari aplikasi")
        print("   • 'l' - Tampilkan daftar wajah")
        print("   • 's' - Simpan database")
        print("\n💡 Gunakan file 'tambah_wajah.py' untuk menambah wajah baru!")
        print("⏹️  Tekan 'q' untuk keluar")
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
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('l'):  # Tampilkan daftar wajah
                self.list_faces()
            elif key == ord('s'):  # Simpan database
                self.save_database()
                print("💾 Database disimpan")
                # self.speak("Database disimpan")  # TTS dinonaktifkan
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Aplikasi ditutup!")
    
    def list_faces(self):
        """Tampilkan daftar nama wajah di database"""
        if not self.faces_database:
            print("📝 Database wajah kosong")
            return
        
        print("\n📋 DAFTAR WAJAH DI DATABASE:")
        print("=" * 40)
        for i, (name, faces) in enumerate(self.faces_database.items(), 1):
            print(f"{i:2d}. {name} ({len(faces)} sample)")
        print("=" * 40)

def main():
    """Fungsi utama"""
    try:
        detector = DeteksiWajah()
        detector.run()
    except KeyboardInterrupt:
        print("\n👋 Aplikasi dihentikan oleh user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()
