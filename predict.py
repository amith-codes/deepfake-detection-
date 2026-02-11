import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import timm
import sys

# -----------------------------
# 1. Device
# -----------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# 2. Load Model
# -----------------------------

model = timm.create_model("efficientnet_b0", pretrained=False)
model.classifier = nn.Linear(model.classifier.in_features, 2)

model.load_state_dict(torch.load("deepfake_model.pth", map_location=device))
model.to(device)
model.eval()

# -----------------------------
# 3. Image Transform
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

class_names = ["fake", "real"]

# -----------------------------
# 4. Prediction Function
# -----------------------------

def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, 1)

    return class_names[predicted.item()], confidence.item() * 100


# -----------------------------
# 5. Run from terminal
# -----------------------------

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py path_to_image.jpg")
        sys.exit()

    image_path = sys.argv[1]
    label, confidence = predict_image(image_path)

    print(f"Prediction: {label}")
    print(f"Confidence: {confidence:.2f}%")
