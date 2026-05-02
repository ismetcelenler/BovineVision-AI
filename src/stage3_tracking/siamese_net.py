import torch
import torch.nn as nn
import torchvision.models as models

class CowSiameseNet(nn.Module):
    """
    Hafif Sıklet (Lightweight) Siamese Ağı.
    MobileNetV2 omurgasını kullanır ve son katmanı 128 boyutlu bir embedding vektörüne indirger.
    Uç cihazlarda (Jetson vs.) çok hızlı çalışması için tasarlanmıştır.
    """
    def __init__(self, embedding_dim=128, pretrained=True):
        super(CowSiameseNet, self).__init__()
        
        # Ön-eğitimli MobileNetV2'yi yükle
        mobilenet = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if pretrained else None)
        
        # Özellik çıkarıcı kısmı (Feature Extractor)
        self.backbone = mobilenet.features
        
        # Çıktıyı belirli bir boyuta (128) indirecek başlık (Head)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(mobilenet.last_channel, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, embedding_dim)
        )
        
    def forward(self, x):
        features = self.backbone(x)
        embedding = self.head(features)
        
        # Triplet Loss veya Cosine Similarity için embeddingleri normalize (L2) et
        embedding = nn.functional.normalize(embedding, p=2, dim=1)
        return embedding

if __name__ == "__main__":
    # Test için dummy input
    model = CowSiameseNet()
    dummy_input = torch.randn(1, 3, 256, 256)
    out = model(dummy_input)
    print("Çıktı şekli (Batch, Embedding Dim):", out.shape) # (1, 128) olmalı
