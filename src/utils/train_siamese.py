import os
import random
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from loguru import logger

# Bizim oluşturduğumuz ağı import edelim
from src.stage3_tracking.siamese_net import CowSiameseNet

class TripletCowDataset(Dataset):
    """
    Her iterasyonda rastgele bir (Çıpa, Pozitif, Negatif) üçlüsü döndüren veri seti.
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.classes = [d for d in os.listdir(root_dir) if os.path.isdir(self.root_dir / d)]
        self.class_to_images = {c: list((self.root_dir / c).glob("*.jpg")) + list((self.root_dir / c).glob("*.png")) for c in self.classes}
        
        # Boş olan klasörleri çıkart
        self.classes = [c for c in self.classes if len(self.class_to_images[c]) >= 2]
        if len(self.classes) < 2:
            raise ValueError("En az 2 inek klasörü ve her birinde en az 2 fotoğraf olmalıdır!")
            
    def __len__(self):
        # Toplam fotoğraf sayısı kadar iterasyon yapalım (epoch başına)
        return sum(len(imgs) for imgs in self.class_to_images.values())
        
    def __getitem__(self, idx):
        # 1. Anchor sınıfını rastgele seç
        anchor_class = random.choice(self.classes)
        
        # 2. Anchor ve Positive görsellerini o sınıftan rastgele seç
        anchor_img_path, positive_img_path = random.sample(self.class_to_images[anchor_class], 2)
        
        # 3. Negative sınıfını farklı bir sınıftan seç
        negative_class = random.choice([c for c in self.classes if c != anchor_class])
        negative_img_path = random.choice(self.class_to_images[negative_class])
        
        anchor_img = Image.open(anchor_img_path).convert("RGB")
        positive_img = Image.open(positive_img_path).convert("RGB")
        negative_img = Image.open(negative_img_path).convert("RGB")
        
        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)
            
        return anchor_img, positive_img, negative_img

def main():
    logger.info("Siamese Ağı Few-Shot Eğitimi Başlıyor...")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Kullanılan cihaz: {device}")
    
    # Veri artırma (Data Augmentation) - Varyasyon eklemek için
    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomHorizontalFlip(), # Sırttan bakıldığı için sağ-sol aynalamak sorun yaratmaz
        transforms.ColorJitter(brightness=0.2, contrast=0.2), # Gece/Gündüz ışık farkları için
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    dataset = TripletCowDataset(root_dir="data/dataset_siamese", transform=transform)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
    
    model = CowSiameseNet(embedding_dim=128, pretrained=True).to(device)
    
    criterion = nn.TripletMarginLoss(margin=1.0, p=2)
    optimizer = optim.Adam(model.parameters(), lr=0.0005)
    
    num_epochs = 25 # Veri az olduğu için epoch sayısını artırıyoruz
    
    # Klasörü hazırla
    os.makedirs("data/models/reid_siamese/weights", exist_ok=True)
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        
        for batch_idx, (anchor, positive, negative) in enumerate(dataloader):
            anchor, positive, negative = anchor.to(device), positive.to(device), negative.to(device)
            
            optimizer.zero_grad()
            
            # Üçü için de özellikleri (embedding) çıkar
            emb_anchor = model(anchor)
            emb_positive = model(positive)
            emb_negative = model(negative)
            
            # Loss hesapla: (d(a,p) - d(a,n) + margin)
            loss = criterion(emb_anchor, emb_positive, emb_negative)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        epoch_loss = running_loss / len(dataloader)
        logger.info(f"Epoch [{epoch+1}/{num_epochs}] - Triplet Loss: {epoch_loss:.4f}")
        
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_path = "data/models/reid_siamese/weights/best_siamese.pt"
            torch.save(model.state_dict(), save_path)
            logger.success(f"Yeni en iyi model kaydedildi -> {save_path}")

if __name__ == "__main__":
    main()
