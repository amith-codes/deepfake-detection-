import os
import zipfile
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import timm

# --------------------------------------------------
# 1. Extract Dataset
# --------------------------------------------------

zip_path = "archive.zip"
extract_path = "dataset"

if not os.path.exists(extract_path):
    print("Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(extract_path)
    print("Extraction complete.")
else:
    print("Dataset already extracted.")

# --------------------------------------------------
# 2. Locate Train and Test Folders (Auto Detect)
# --------------------------------------------------

train_path = None
test_path = None

for root, dirs, files in os.walk(extract_path):
    for d in dirs:
        if "train" in d.lower():
            train_path = os.path.join(root, d)
        if "test" in d.lower():
            test_path = os.path.join(root, d)

if train_path is None or test_path is None:
    raise Exception("Could not find train and test folders inside dataset.")

print("Train folder:", train_path)
print("Test folder:", test_path)

# Validate class folders
if not os.path.isdir(os.path.join(train_path, "real")) or \
   not os.path.isdir(os.path.join(train_path, "fake")):
    raise Exception("Train folder must contain 'real' and 'fake' subfolders.")

if not os.path.isdir(os.path.join(test_path, "real")) or \
   not os.path.isdir(os.path.join(test_path, "fake")):
    raise Exception("Test folder must contain 'real' and 'fake' subfolders.")

# --------------------------------------------------
# 3. Device Setup
# --------------------------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# 4. Transforms
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

# --------------------------------------------------
# 5. Load Dataset
# --------------------------------------------------

train_dataset = datasets.ImageFolder(train_path, transform=train_transform)
test_dataset = datasets.ImageFolder(test_path, transform=test_transform)

print("Classes:", train_dataset.classes)
print("Train size:", len(train_dataset))
print("Test size:", len(test_dataset))

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

# --------------------------------------------------
# 6. Model Setup
# --------------------------------------------------

model = timm.create_model("efficientnet_b0", pretrained=True)
model.classifier = nn.Linear(model.classifier.in_features, 2)
model = model.to(device)

# --------------------------------------------------
# 7. Loss and Optimizer
# --------------------------------------------------

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# --------------------------------------------------
# 8. Evaluation Function
# --------------------------------------------------

def evaluate():
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return 100 * correct / total

# --------------------------------------------------
# 9. Training Loop
# --------------------------------------------------

epochs = 10

for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_acc = 100 * correct / total
    test_acc = evaluate()

    print(
        f"Epoch {epoch+1}/{epochs} | "
        f"Loss: {running_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}% | "
        f"Test Acc: {test_acc:.2f}%"
    )

# --------------------------------------------------
# 10. Save Model
# --------------------------------------------------

torch.save(model.state_dict(), "deepfake_model.pth")
print("Model saved as deepfake_model.pth")
