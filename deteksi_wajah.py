import cv2
import time
import os
import pickle
import numpy as np

class DeteksiWajah:
    def __init__(self):
        """Inisialisasi sistem deteksi wajah"""
        print("🔧 Menginisialisasi sistem deteksi wajah...")
        
        # Inisialisasi OpenCV face detector
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # Profile face cascades untuk deteksi dari samping
        try:
            self.profile_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_profileface.xml'
            )
            print("✅ Profile face detector dimuat")
        except:
            self.profile_cascade = None
            print("⚠️  Profile face detector tidak tersedia")
        
        # Muat beberapa frontal cascades untuk meningkatkan recall
        self.extra_frontal_cascades = []
        try:
            alt2 = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
            )
            if not alt2.empty():
                self.extra_frontal_cascades.append(alt2)
                print("✅ Alt2 cascade dimuat")
        except Exception:
            pass
        
        try:
            alt_tree = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_alt_tree.xml'
            )
            if not alt_tree.empty():
                self.extra_frontal_cascades.append(alt_tree)
                print("✅ Alt tree cascade dimuat")
        except Exception:
            pass
        
        try:
            lbp = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'lbpcascade_frontalface.xml'
            )
            if not lbp.empty():
                self.extra_frontal_cascades.append(lbp)
                print("✅ LBP cascade dimuat")
        except Exception:
            pass

        # Eye cascade untuk validasi wajah
        try:
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_eye.xml'
            )
            print("✅ Eye detector dimuat")
        except:
            self.eye_cascade = None
            print("⚠️  Eye detector tidak tersedia")
        
        # LBPH Face Recognizer
        self.face_recognizer = None
        try:
            if hasattr(cv2, 'face') and hasattr(cv2.face, 'LBPHFaceRecognizer_create'):
                self.face_recognizer = cv2.face.LBPHFaceRecognizer_create()
                print("✅ LBPH Face Recognizer aktif")
            else:
                print("⚠️  LBPH Face Recognizer tidak tersedia. Menggunakan template matching")
        except Exception as e:
            print(f"⚠️  Gagal inisialisasi LBPH: {e}. Menggunakan template matching")
        
        # Database wajah
        self.faces_database = {}
        self.face_labels = {}
        self.label_counter = 0
        
        # Load database jika ada
        self.load_database()
        
        # Folder untuk menyimpan foto
        self.photos_folder = "foto_wajah"
        if not os.path.exists(self.photos_folder):
            os.makedirs(self.photos_folder)
        
        print("✅ Sistem deteksi wajah siap!")
    
    def load_database(self):
        """Load database wajah dari file"""
        try:
            if os.path.exists('database_wajah.pkl'):
                with open('database_wajah.pkl', 'rb') as f:
                    self.faces_database = pickle.load(f)
                print(f"✅ Database wajah dimuat: {len(self.faces_database)} wajah tersimpan")
                
                # Debug: tampilkan isi database
                print("\n📋 Database yang dimuat:")
                for name, faces in self.faces_database.items():
                    print(f"   - {name}: {len(faces)} sampel")
                
                # Load face recognizer model jika ada
                if self.face_recognizer is not None and os.path.exists('face_recognizer_model.yml'):
                    self.face_recognizer.read('face_recognizer_model.yml')
                    print("✅ Face recognizer model dimuat")
                
                # Load face labels jika ada
                if os.path.exists('face_labels.pkl'):
                    with open('face_labels.pkl', 'rb') as f:
                        self.face_labels = pickle.load(f)
                    print(f"✅ Face labels dimuat: {len(self.face_labels)} labels")
            else:
                print("⚠️  Database wajah tidak ditemukan. Silakan tambahkan wajah dengan tambah_wajah.py")
                    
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
                
                # Simpan face labels
                with open('face_labels.pkl', 'wb') as f:
                    pickle.dump(self.face_labels, f)
                
        except Exception as e:
            print(f"❌ Error training face recognizer: {e}")
    
    def preprocess_face(self, face_image):
        """Preprocess wajah untuk hasil yang lebih baik"""
        try:
            # Konversi ke grayscale
            if len(face_image.shape) == 3:
                gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_image
            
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
            if len(face_image.shape) == 3:
                gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
            else:
                gray = face_image
            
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
    
    def recognize_face(self, face_image):
        """Kenali wajah menggunakan LBPH Face Recognizer atau template matching"""
        try:
            if len(self.faces_database) == 0:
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
            
            # Gunakan LBPH Face Recognizer jika tersedia
            if self.face_recognizer is not None and len(self.face_labels) > 0:
                try:
                    label, confidence = self.face_recognizer.predict(processed_face)
                    # Convert confidence (lower is better untuk LBPH)
                    confidence_percent = max(0, 100 - confidence)
                    
                    if confidence_percent > 50 and label in self.face_labels:
                        return self.face_labels[label], confidence_percent, quality_score
                    else:
                        # Fallback ke template matching
                        return self.recognize_face_fallback(processed_face, quality_score)
                except Exception as e:
                    print(f"⚠️  LBPH prediction error: {e}")
                    # Fallback ke template matching
                    return self.recognize_face_fallback(processed_face, quality_score)
            
            # Fallback ke template matching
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
                    # Pastikan ukuran sama
                    if stored_face.shape != processed_face.shape:
                        stored_face = cv2.resize(stored_face, (100, 100))
                    
                    result = cv2.matchTemplate(processed_face, stored_face, cv2.TM_CCOEFF_NORMED)
                    _, confidence, _, _ = cv2.minMaxLoc(result)
                    
                    if confidence > best_confidence:
                        best_confidence = confidence
                        best_match = name
            
            # Threshold untuk pengenalan (diturunkan dari 0.6 ke 0.5)
            if best_confidence > 0.5:
                return best_match, best_confidence * 100, quality_score
            else:
                return "Tidak Dikenal", best_confidence * 100, quality_score
                
        except Exception as e:
            print(f"❌ Error in fallback recognition: {e}")
            return "Tidak Dikenal", 0, quality_score
    
    def detect_faces_advanced(self, frame):
        """Deteksi wajah yang lebih pintar dengan multiple cascades"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,      # Turunkan dari 1.05
            minNeighbors=5,       # Naikkan dari 3
            minSize=(80, 80),     # Naikkan ukuran minimum
            maxSize=(300, 300)    # Tambah ukuran maksimum
        )
        return faces

    @staticmethod
    def _nms_iou(boxes, iou_threshold=0.35):
        """Non-Maximum Suppression berbasis IoU"""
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
        """Deteksi dan kenali wajah dalam frame"""
        faces = self.detect_faces_advanced(frame)
        
        face_count = 0
        if len(faces) > 0 and faces.ndim == 2 and faces.shape[1] == 4:
            for face in faces:
                x, y, w, h = face.astype(int)
                
                # Validasi koordinat
                if x < 0 or y < 0 or x+w > frame.shape[1] or y+h > frame.shape[0]:
                    continue
                
                # Ambil ROI wajah
                face_roi = frame[y:y+h, x:x+w]
                if face_roi.size == 0:
                    continue

                # Hitung kualitas wajah
                quality_score, _ = self.calculate_face_quality(face_roi)
                
                # Skip wajah berkualitas rendah
                if quality_score < 30:
                    continue
                
                # Kenali wajah
                name, confidence, _ = self.recognize_face(face_roi)

                # Tentukan warna berdasarkan confidence
                if confidence > 70:
                    color = (0, 255, 0)  # Hijau - sangat yakin
                elif confidence > 50:
                    color = (0, 255, 255)  # Kuning - cukup yakin
                else:
                    color = (0, 0, 255)  # Merah - tidak yakin
                    if confidence < 45:
                        name = "Tidak Dikenal"

                # Gambar kotak wajah
                thickness = max(2, int(confidence / 25))
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, thickness)

                # Label dengan nama dan confidence
                if confidence > 45:
                    label = f"{name} ({confidence:.1f}%)"
                else:
                    label = name

                # Setting font
                font = cv2.FONT_HERSHEY_DUPLEX
                font_scale = 0.6
                text_thickness = 2

                # Ukuran teks
                (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, text_thickness)

                # Background hitam untuk teks
                cv2.rectangle(frame,
                            (x, y - text_h - 10),
                            (x + text_w + 10, y),
                            (0, 0, 0),
                            -1)

                # Tulis teks
                cv2.putText(frame, 
                           label,
                           (x + 5, y - 5),
                           font,
                           font_scale,
                           (255, 255, 255),
                           text_thickness)

                # Bar kualitas wajah
                quality_bar_length = int((w * quality_score) / 100)
                cv2.rectangle(frame,
                            (x, y + h + 5),
                            (x + quality_bar_length, y + h + 10),
                            color,
                            -1)

                face_count += 1

        # Info jumlah wajah terdeteksi
        cv2.putText(frame,
                    f"Wajah: {face_count}",
                    (10, 30),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.8,
                    (0, 255, 0),
                    2)
        
        # Info database
        cv2.putText(frame,
                    f"DB: {len(self.faces_database)} wajah",
                    (10, 60),
                    cv2.FONT_HERSHEY_DUPLEX,
                    0.6,
                    (255, 255, 0),
                    2)
        
        return face_count
    
    def list_faces(self):
        """Tampilkan daftar nama wajah di database"""
        if not self.faces_database:
            print("📝 Database wajah kosong")
            return
        
        print("\n📋 DAFTAR WAJAH DI DATABASE:")
        print("=" * 40)
        for i, (name, faces) in enumerate(self.faces_database.items(), 1):
            print(f"{i:2d}. {name} ({len(faces)} sampel)")
        print("=" * 40 + "\n")
    
    def run(self):
        """Jalankan aplikasi deteksi wajah"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Tidak dapat membuka kamera")
            return
        
        # Set resolusi kamera
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("\n📷 Membuka kamera...")
        time.sleep(1)
        
        # Buat window
        window_name = 'Deteksi Wajah - Tekan Q untuk keluar'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 800, 600)
        
        print("\n🚀 Aplikasi Deteksi Wajah dimulai!")
        print("\n📋 Kontrol:")
        print("   • 'q' - Keluar dari aplikasi")
        print("   • 'l' - Tampilkan daftar wajah")
        print("   • 's' - Simpan database")
        print("\n💡 Gunakan 'tambah_wajah.py' untuk menambah wajah baru!")
        
        frame_count = 0
        fps_start_time = time.time()
        fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Tidak dapat membaca frame")
                break
            
            # FPS calculation
            frame_count += 1
            if frame_count >= 30:
                fps = 30 / (time.time() - fps_start_time)
                fps_start_time = time.time()
                frame_count = 0
            
            # Flip frame untuk mirror effect
            frame = cv2.flip(frame, 1)
            
            # Deteksi wajah
            self.detect_faces(frame)
            
            # Tampilkan FPS
            cv2.putText(frame,
                       f"FPS: {fps:.1f}",
                       (frame.shape[1] - 120, 30),
                       cv2.FONT_HERSHEY_DUPLEX,
                       0.6,
                       (255, 255, 255),
                       2)
            
            # Tampilkan frame
            cv2.imshow(window_name, frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n👋 Keluar dari aplikasi...")
                break
            elif key == ord('l'):
                self.list_faces()
            elif key == ord('s'):
                self.save_database()
                print("💾 Database disimpan!")
        
        # Cleanup
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Aplikasi ditutup!")

def main():
    """Fungsi utama"""
    try:
        print("\n" + "="*50)
        print("🎯 SISTEM DETEKSI DAN PENGENALAN WAJAH")
        print("="*50 + "\n")
        
        detector = DeteksiWajah()
        detector.run()
        
    except KeyboardInterrupt:
        print("\n\n👋 Aplikasi dihentikan oleh user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()