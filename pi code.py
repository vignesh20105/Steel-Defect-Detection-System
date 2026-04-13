# =============================================================================
# Final Classification Script for Raspberry Pi
# =============================================================================
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

# --- A. Import the Grad-CAM library ---
# Ensure you have installed it using: pip install grad-cam
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# --- B. Define Your Custom CNN Model Architecture ---
# This class definition must be identical to the one in your training script.
class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super(CustomCNN, self).__init__()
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
            # This is the target layer for Grad-CAM (the 9th layer, index 8)
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 28 * 28, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        # Flatten the output for the classifier
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# --- C. Configuration and Setup ---
# All user-configurable parts are here
IMAGE_TO_TEST = "In_1.bmp"  # <-- CHANGE THIS TO YOUR IMAGE FILE
MODEL_FILE = "custom_cnn_metal.pth"
CLASS_NAMES = ["Crazing", "Inclusion", "Patches", "Pitted", "Rolled", "Scratches"]

# Set the device to CPU, as Raspberry Pi does not have a GPU
device = torch.device("cpu")


# --- D. CRITICAL: Image Preprocessing Pipeline ---
# This MUST match the "valid" transform from your training script for accurate results.
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])


# --- E. Load the Trained Model ---
# Instantiate your custom model
model = CustomCNN(num_classes=len(CLASS_NAMES)).to(device)

try:
    # Load the state dictionary, mapping it to the CPU
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    print(f"✅ Model '{MODEL_FILE}' loaded successfully.")
except FileNotFoundError:
    print(f"❌ ERROR: The model file '{MODEL_FILE}' was not found.")
    print("Please make sure it's in the same folder as this script.")
    exit() # Exit the script if the model can't be found

# Set the model to evaluation mode (important for layers like Dropout)
model.eval()


# --- F. Load Image and Make a Prediction ---
try:
    # Load the image using Pillow
    img_pil = Image.open(IMAGE_TO_TEST).convert("RGB")

    # Prepare image for visualization (before normalization)
    # This creates a NumPy version of the image with pixel values from 0 to 1
    rgb_img_for_display = np.array(img_pil.resize((224, 224))) / 255.0

    # Apply the transformations and add a batch dimension
    input_tensor = transform(img_pil).unsqueeze(0).to(device)

    # Get the model's prediction
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        predicted_class_index = probabilities.argmax().item()
        confidence = probabilities[predicted_class_index].item()

    predicted_class_name = CLASS_NAMES[predicted_class_index]
    print(f"🧠 Prediction: '{predicted_class_name}' (Confidence: {confidence:.2f})")

except FileNotFoundError:
    print(f"❌ ERROR: The image file '{IMAGE_TO_TEST}' was not found.")
    exit()


# --- G. Generate and Display Grad-CAM Visualization ---
# Define the target layer for your custom model
target_layer = [model.features[8]]

# Initialize Grad-CAM
cam = GradCAM(model=model, target_layers=target_layer)
targets = [ClassifierOutputTarget(predicted_class_index)]

# Generate the heatmap
grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
grayscale_cam = grayscale_cam[0, :] # Get the heatmap for the first (and only) image

# Overlay the heatmap on the original image for visualization
visualization = show_cam_on_image(rgb_img_for_display, grayscale_cam, use_rgb=True)

# Create the plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

# Display original image
ax1.imshow(img_pil.resize((224, 224)))
ax1.set_title("Original Image")
ax1.axis('off')

# Display image with Grad-CAM overlay
ax2.imshow(visualization)
ax2.set_title(f"Grad-CAM Overlay: '{predicted_class_name}'")
ax2.axis('off')

plt.tight_layout()
print("✅ Displaying results. Close the plot window to exit.")
plt.show()