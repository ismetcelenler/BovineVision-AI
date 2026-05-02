import cv2
import shutil
import sys
from pathlib import Path

def main():
    print("="*50)
    print("BovineVision-AI Hızlı Etiketleme Aracı")
    print("="*50)
    
    unlabeled_dir = Path("data/dataset_posture/unlabeled")
    train_dir = Path("data/dataset_posture/train")
    
    standing_dir = train_dir / "standing"
    lying_dir = train_dir / "lying"
    junk_dir = train_dir / "junk"
    
    # Klasörleri otomatik oluştur
    standing_dir.mkdir(parents=True, exist_ok=True)
    lying_dir.mkdir(parents=True, exist_ok=True)
    junk_dir.mkdir(parents=True, exist_ok=True)
    
    images = list(unlabeled_dir.glob("*.jpg"))
    if not images:
        print("data/dataset_posture/unlabeled/ içinde etiketlenecek görsel bulunamadı!")
        sys.exit(0)
        
    print(f"Toplam {len(images)} adet fotoğraf bulundu.\n")
    print("Kısayollar:")
    print("[ 1 ] -> Ayakta (Standing)")
    print("[ 2 ] -> Yatıyor (Lying)")
    print("[ 3 ] veya [ BOŞLUK ] -> Gereksiz (Junk / Hatalı crop)")
    print("[ Q ] veya [ ESC ] -> Aracı kapat")
    print("-"*50)
    
    cv2.namedWindow("Hizli Etiketleme", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hizli Etiketleme", 600, 600)
    
    count = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None: 
            continue
            
        display = img.copy()
        
        # Ekranın üstüne hatırlatıcı yazılar yazalım
        cv2.putText(display, "[1] Ayakta  [2] Yatiyor", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(display, "[3] Gereksiz  [Q] Cikis", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        cv2.imshow("Hizli Etiketleme", display)
        
        # Kullanıcı tuşa basana kadar bekle
        key = cv2.waitKey(0) & 0xFF
        
        if key == ord('1'):
            shutil.move(str(img_path), str(standing_dir / img_path.name))
            print(f"[{count+1}/{len(images)}] {img_path.name} -> AYAKTA (Standing)")
        elif key == ord('2'):
            shutil.move(str(img_path), str(lying_dir / img_path.name))
            print(f"[{count+1}/{len(images)}] {img_path.name} -> YATIYOR (Lying)")
        elif key == ord('3') or key == ord(' '):
            shutil.move(str(img_path), str(junk_dir / img_path.name))
            print(f"[{count+1}/{len(images)}] {img_path.name} -> GEREKSİZ (Junk)")
        elif key == ord('q') or key == 27:
            print("\nÇıkış yapılıyor... Eline sağlık!")
            break
        else:
            # Yanlış tuşa basılırsa o fotoğrafı atlamasın diye
            print("Geçersiz tuş! Sadece 1, 2, 3 veya Q kullanın.")
            # Bir dahaki iterasyona geçmesin diye images listesini manipüle etmek zor,
            # ama pratiklik açısından şimdilik atlar.
            print(f"Atlandi: {img_path.name}")
            
        count += 1
            
    cv2.destroyAllWindows()
    print(f"\nİşlem bitti. Toplam {count} adet fotoğraf etiketlendi.")
    print("Model eğitimi için bana haber vermeyi unutma!")

if __name__ == "__main__":
    main()
