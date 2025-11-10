import pickle
import os
import shutil

def load_database():
    """Load database wajah"""
    try:
        with open('database_wajah.pkl', 'rb') as f:
            return pickle.load(f)
    except:
        print("❌ Database tidak ditemukan")
        return {}

def show_faces():
    """Tampilkan semua wajah dalam database"""
    db = load_database()
    if not db:
        print("\n📝 Database kosong!")
        return
    
    print("\n📋 DAFTAR WAJAH:")
    print("="*40)
    for idx, (name, faces) in enumerate(db.items(), 1):
        print(f"{idx}. {name} ({len(faces)} foto)")
    print("="*40)

def delete_face():
    """Hapus wajah dari database"""
    db = load_database()
    if not db:
        return
    
    show_faces()
    try:
        name = input("\n✏️ Masukkan nama yang akan dihapus: ").strip()
        if name in db:
            # Hapus dari database
            del db[name]
            
            # Simpan database yang sudah diupdate
            with open('database_wajah.pkl', 'wb') as f:
                pickle.dump(db, f)
            
            # Hapus foto terkait
            for file in os.listdir('foto_wajah'):
                if file.startswith(f"{name}_"):
                    os.remove(os.path.join('foto_wajah', file))
            
            print(f"✅ Wajah {name} berhasil dihapus!")
        else:
            print("❌ Nama tidak ditemukan dalam database")
    except Exception as e:
        print(f"❌ Error: {e}")

def reset_all():
    """Reset seluruh database"""
    try:
        if os.path.exists('database_wajah.pkl'):
            os.remove('database_wajah.pkl')
        if os.path.exists('face_labels.pkl'):
            os.remove('face_labels.pkl')
        if os.path.exists('face_recognizer_model.yml'):
            os.remove('face_recognizer_model.yml')
        
        # Reset folder foto
        if os.path.exists('foto_wajah'):
            shutil.rmtree('foto_wajah')
            os.makedirs('foto_wajah')
        
        print("✅ Database berhasil direset!")
    except Exception as e:
        print(f"❌ Error: {e}")

def main():
    while True:
        print("\n🔧 MANAGEMENT DATABASE WAJAH")
        print("="*40)
        print("1. Lihat daftar wajah")
        print("2. Hapus wajah")
        print("3. Reset semua data")
        print("4. Keluar")
        print("="*40)
        
        choice = input("Pilih menu (1-4): ").strip()
        
        if choice == '1':
            show_faces()
        elif choice == '2':
            delete_face()
        elif choice == '3':
            confirm = input("⚠️ PERINGATAN: Semua data akan dihapus! Lanjutkan? (y/n): ")
            if confirm.lower() == 'y':
                reset_all()
        elif choice == '4':
            print("👋 Program selesai!")
            break
        else:
            print("❌ Pilihan tidak valid!")

if __name__ == "__main__":
    main()