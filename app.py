from flask import Flask, request, jsonify, render_template
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from PIL import Image

from MainMicrobiome import MicrobiomeBrain

app = Flask(__name__)

# -------- LOAD MODEL --------
model = MicrobiomeBrain()
model.load_state_dict(torch.load("microbiome.pth", map_location="cpu"))
model.eval()

classes = ["DIRT", "GRASS", "LEAF", "MIX"]

transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])

# -------- CALCULATE MODEL ACCURACY --------
def calculate_accuracy(folder):
    dataset = ImageFolder(folder, transform=transform)
    loader = DataLoader(dataset, batch_size=8)

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return round((correct/total)*100, 2)

MODEL_ACCURACY = calculate_accuracy("data/train")

# -------- HOME PAGE --------
@app.route("/")
def home():
    return render_template("SF.html", accuracy=MODEL_ACCURACY)

# -------- PREDICTION --------
@app.route("/predict", methods=["POST"])
def predict():
    file = request.files["image"]
    img = Image.open(file).convert("RGB")

    tensor = transform(img).unsqueeze(0)

    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)[0]

    return jsonify({
        "prediction": classes[torch.argmax(probs).item()],
        "probs": [float(p) for p in probs]
    })

# -------- RUN --------
if __name__ == "__main__":
    app.run(debug=True)