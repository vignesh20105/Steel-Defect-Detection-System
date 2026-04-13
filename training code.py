import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Fix OpenMP warning

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import cv2
import random
import glob
from PIL import Image

# Added imports for confusion matrix
from sklearn.metrics import confusion_matrix
import seaborn as sns
import pandas as pd

# -----------------------------
# Paths
# -----------------------------
# PLEASE UPDATE THIS PATH to your dataset location
data_dir = r"D:\Project\Mini Project\NEU Metal Surface Defects Data"
train_dir = os.path.join(data_dir, "train")
valid_dir = os.path.join(data_dir, "valid")
test_dir  = os.path.join(data_dir, "test")
# New model path for our custom model
model_path = "custom_cnn_metal.pth"

# Check if paths exist
if not os.path.isdir(data_dir):
    print(f"Error: The specified data directory does not exist: {data_dir}")
    print("Please update the 'data_dir' variable to the correct path.")
    exit()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# -----------------------------
# Data transforms (Unchanged)
# -----------------------------
data_transforms = {
    "train": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ]),
    "valid": transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
}

# -----------------------------
# Load datasets (Unchanged)
# -----------------------------
image_datasets = {
    "train": datasets.ImageFolder(train_dir, transform=data_transforms["train"]),
    "valid": datasets.ImageFolder(valid_dir, transform=data_transforms["valid"]),
    "test": datasets.ImageFolder(test_dir, transform=data_transforms["valid"])
}

dataloaders = {
    "train": DataLoader(image_datasets["train"], batch_size=32, shuffle=True),
    "valid": DataLoader(image_datasets["valid"], batch_size=32, shuffle=False),
    "test": DataLoader(image_datasets["test"], batch_size=32, shuffle=False)
}

class_names = image_datasets["train"].classes
print(f"Classes found: {class_names}")


# ---------------------------------------------------
# Build a Custom CNN Model from Scratch
# ---------------------------------------------------
class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()
        # Feature extractor: a sequence of convolutional and pooling layers
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            # This is the target layer for Grad-CAM
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Classifier: fully connected layers
        self.classifier = nn.Sequential(
            nn.Linear(64 * 28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(0.5), # Using dropout for regularization
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# -----------------------------
# Instantiate and Train the Custom Model
# -----------------------------
model = CustomCNN(num_classes=len(class_names)).to(device)

if os.path.exists(model_path):
    print(f"Loading trained custom model from {model_path}...")
    model.load_state_dict(torch.load(model_path, map_location=device))
else:
    print("Training a new custom CNN model...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 10 

    for epoch in range(num_epochs):
        print("-" * 10)
        print(f"Epoch {epoch+1}/{num_epochs}")
        for phase in ["train", "valid"]:
            if phase == "train":
                model.train()
            else:
                model.eval()
            running_loss, running_corrects = 0.0, 0
            for inputs, labels in dataloaders[phase]:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)
                    if phase == "train":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            epoch_loss = running_loss / len(image_datasets[phase])
            epoch_acc = running_corrects.double() / len(image_datasets[phase])
            print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

model.eval()

# -----------------------------
# Grad-CAM class (Unchanged)
# -----------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        target_layer.register_forward_hook(self.save_activation)
        target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x, class_idx=None):
        output = self.model(x)
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0][class_idx] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

# -----------------------------------------------------------------------------
# Point Grad-CAM to the last convolutional layer of our CUSTOM model
# -----------------------------------------------------------------------------
target_layer = model.features[8]
gradcam = GradCAM(model, target_layer)

print("\nDisplaying Grad-CAM on 6 random validation images...")
indices = random.sample(range(len(image_datasets["valid"])), 6)

plt.figure(figsize=(12, 12))
for i, idx in enumerate(indices):
    img_tensor, true_label = image_datasets["valid"][idx]
    input_tensor = img_tensor.unsqueeze(0).to(device)
    cam = gradcam(input_tensor)
    img = img_tensor.permute(1, 2, 0).numpy()
    img = np.clip(img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = np.float32(heatmap) / 255
    overlay = heatmap*0.5 + img*0.5
    overlay = overlay / np.max(overlay)
    with torch.no_grad():
        output = model(input_tensor)
        _, pred_label = torch.max(output, 1)
    plt.subplot(6, 2, 2*i + 1)
    plt.imshow(img)
    plt.title(f"True: {class_names[true_label]}")
    plt.axis('off')
    plt.subplot(6, 2, 2*i + 2)
    plt.imshow(overlay)
    plt.title(f"Pred: {class_names[pred_label.item()]}")
    plt.axis('off')
plt.tight_layout()
plt.show()


# --------------------------------------------------------------------------
# Generate and Display the Confusion Matrix on the Test Set
# --------------------------------------------------------------------------
print("\nGenerating confusion matrix on the test set...")
all_preds = []
all_labels = []
with torch.no_grad():
    for inputs, labels in dataloaders["test"]:
        # THIS IS THE CORRECTED SECTION
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

cm = confusion_matrix(all_labels, all_preds)
df_cm = pd.DataFrame(cm, index=class_names, columns=class_names)

plt.figure(figsize=(10, 7))
sns.heatmap(df_cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix on Test Set')
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.show()


# --------------------------------------------------------------------------
# Test a Single Random Image from the Test Folder (Unchanged)
# --------------------------------------------------------------------------
print("\nTesting a single random image from the test set...")
all_test_images = glob.glob(os.path.join(test_dir, "*", "*.*"))
if not all_test_images:
    print(f"Error: No images found in the test directory: {test_dir}")
else:
    random_img_path = random.choice(all_test_images)
    true_label_name = os.path.basename(os.path.dirname(random_img_path))
    print(f"Selected image: {os.path.basename(random_img_path)}")
    print(f"True Class: {true_label_name}")

    img_pil = Image.open(random_img_path).convert('RGB')
    input_tensor = data_transforms["valid"](img_pil).unsqueeze(0).to(device)

    cam = gradcam(input_tensor)
    with torch.no_grad():
        output = model(input_tensor)
        _, pred_label_idx = torch.max(output, 1)
        pred_label_name = class_names[pred_label_idx.item()]
    
    print(f"Predicted Class: {pred_label_name}")

    img_display = input_tensor.squeeze(0).cpu().permute(1, 2, 0).numpy()
    img_display = np.clip(img_display * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    heatmap = np.float32(heatmap) / 255
    
    overlay = heatmap * 0.5 + img_display * 0.5
    overlay = overlay / np.max(overlay)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    ax1.imshow(img_display)
    ax1.set_title(f"Original Image\nTrue Class: {true_label_name}")
    ax1.axis('off')

    ax2.imshow(overlay)
    ax2.set_title(f"Grad-CAM Overlay\nPredicted Class: {pred_label_name}")
    ax2.axis('off')

    plt.tight_layout()
    plt.show()