import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from PIL import Image, ImageFile
import matplotlib.pyplot as plt
import os

ImageFile.LOAD_TRUNCATED_IMAGES = True

class MicrobiomeBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(32, 4)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def train_model():
    dataset = ImageFolder("data/train", transform=transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)
    model = MicrobiomeBrain()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(10):
        total_loss = 0
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}: loss={total_loss:.3f}")
    torch.save(model.state_dict(), "microbiome.pth")
    print("Model trained and saved!")

def classify_sample(image_path):
    if not os.path.exists(image_path):
        print("Image not found")
        return
    model = MicrobiomeBrain()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load("microbiome.pth"))
    model.to(device)
    model.eval()
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1).squeeze().cpu().numpy()
    classes = ["DIRT", "GRASS", "LEAF", "MIX"]
    prediction = torch.argmax(output).item()
    print(f"This looks like {classes[prediction]}!")
    plt.bar(classes, probs)
    plt.title("AI Confidence")
    plt.ylabel("Confidence")
    plt.ylim(0,1)
    plt.show()

print("Microbiome AI Logic Engine: ONLINE")

if __name__ == "__main__":
    if not os.path.exists("microbiome.pth"):
        print("Model file not found. Starting training...")
        train_model()
    else:
        print("Model found. Ready for operations.")
        
    print("\n--- Testing on a Random Sample ---")
    
    all_images = []
    for root, dirs, files in os.walk("data/train"):
        for file in files:
            if file.endswith(".png"):
                all_images.append(os.path.join(root, file))
    
    import random
    if all_images:
        random_image = random.choice(all_images)
        print(f"Selected image: {random_image}")
        classify_sample(random_image)
    else:
        print("No images found to test!")