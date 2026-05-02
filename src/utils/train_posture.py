"""
BovineVision-AI — Posture (Duruş) Modeli Eğitimi V2 (Data Leakage Önlemli)

Data Leakage'ı (Veri Sızıntısı) önlemek için veriler rastgele DEĞİL,
dosya isimlerine (yani videolardan çıkarılma sırasına) göre sıralanır.
Böylece aynı videodan alınan benzer kareler Train ve Validation setlerine
karışmaz.

%70 Train, %15 Validation, %15 Test olarak bölünür ve yolo11n-cls.pt modeli eğitilir.
"""

import sys
import os
import shutil
import math
from pathlib import Path
from ultralytics import YOLO
from loguru import logger

def reorganize_dataset(dataset_dir: Path):
    """
    Data leakage'ı önlemek için tüm veriyi toplayıp, dosya adına (kronolojik/video sırası)
    göre sıralar ve Train(%70), Val(%15), Test(%15) olarak ardışık (sequential) böler.
    """
    classes = ["standing", "lying"]
    
    # 1. Tüm dosyaları geçici bir havuzda topla (Sınıfları koruyarak)
    pool_dir = dataset_dir / "pool"
    for cls in classes:
        (pool_dir / cls).mkdir(parents=True, exist_ok=True)
        
    for split in ["train", "val", "test"]:
        split_dir = dataset_dir / split
        if not split_dir.exists(): continue
        
        for cls in classes:
            cls_dir = split_dir / cls
            if not cls_dir.exists(): continue
            
            for img in cls_dir.glob("*.jpg"):
                shutil.move(str(img), str(pool_dir / cls / img.name))
                
    # 2. Şimdi pool_dir içinden sıralı okuyup sızıntı (leakage) olmayacak şekilde dağıt
    train_dir = dataset_dir / "train"
    val_dir = dataset_dir / "val"
    test_dir = dataset_dir / "test"
    
    for cls in classes:
        cls_pool = pool_dir / cls
        # Dosya adları cow_0000, cow_0001 şeklinde gittiği için alfabetik sıralama = video sırasıdır.
        images = sorted(list(cls_pool.glob("*.jpg")), key=lambda x: x.name)
        
        if not images: continue
        
        total = len(images)
        train_end = int(total * 0.70)
        val_end = int(total * 0.85)
        
        train_imgs = images[:train_end]
        val_imgs = images[train_end:val_end]
        test_imgs = images[val_end:]
        
        (train_dir / cls).mkdir(parents=True, exist_ok=True)
        (val_dir / cls).mkdir(parents=True, exist_ok=True)
        (test_dir / cls).mkdir(parents=True, exist_ok=True)
        
        for img in train_imgs: shutil.move(str(img), str(train_dir / cls / img.name))
        for img in val_imgs: shutil.move(str(img), str(val_dir / cls / img.name))
        for img in test_imgs: shutil.move(str(img), str(test_dir / cls / img.name))
        
        logger.info(f"Sınıf '{cls}': {len(train_imgs)} Train, {len(val_imgs)} Val, {len(test_imgs)} Test (Leakage Korumalı)")
        
    # Pool klasörünü temizle
    try:
        shutil.rmtree(pool_dir)
    except:
        pass

def main():
    logger.info("=" * 60)
    logger.info("YOLOv11 Posture Eğitimi (Data Leakage Korumalı) Başlıyor")
    logger.info("=" * 60)
    
    dataset_dir = Path("data/dataset_posture")
    
    # 1. Veri setini Data Leakage'a karşı kronolojik böl
    reorganize_dataset(dataset_dir)
    
    abs_dataset_dir = str(dataset_dir.absolute())
    
    # 2. Modeli yükle
    logger.info("YOLOv11 Nano Sınıflandırma modeli yükleniyor...")
    model = YOLO("yolo11n-cls.pt")
    
    # 3. Eğitimi başlat
    logger.info("Eğitim başlatılıyor...")
    
    results = model.train(
        data=abs_dataset_dir,
        epochs=30,
        imgsz=128,
        batch=16,
        device="cuda:0" if __import__("torch").cuda.is_available() else "cpu",
        project="data/models",
        name="posture_classifier",
        exist_ok=True
    )
    
    # 4. Bağımsız Test Seti üzerinde değerlendirme yap
    logger.info("\nEğitim bitti. Model daha önce HİÇ GÖRMEDİĞİ TEST SETİ üzerinde test ediliyor...")
    metrics = model.val(data=abs_dataset_dir, split="test")
    
    top1 = metrics.top1
    
    logger.success("=" * 60)
    logger.success(f"YENİDEN EĞİTİM TAMAMLANDI! TEST SETİ BAŞARISI: %{top1*100:.2f}")
    logger.success("Yeni model şuraya kaydedildi: data/models/posture_classifier/weights/best.pt")

if __name__ == "__main__":
    main()
