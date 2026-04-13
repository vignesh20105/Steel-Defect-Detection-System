import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import time

# -----------------------------
# Device
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Paths & Classes
# -----------------------------
model_path = "resnet18_metal.pth"
class_names = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in-scale", "scratches"]

# -----------------------------
# Load model
# -----------------------------
model = models.resnet18(pretrained=True)
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, len(class_names))
model = model.to(device)
model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
model.eval()

# -----------------------------
# Grad-CAM class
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
        loss = output[0, class_idx]
        loss.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

gradcam = GradCAM(model, model.layer4[1].conv2)

# -----------------------------
# Transform
# -----------------------------
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# Detect metal surface
# -----------------------------
def detect_metal_surface(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blur, 160, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 20000:
        return None
    x, y, w, h = cv2.boundingRect(largest)
    return (x, y, w, h)

# -----------------------------
# Real-time Webcam Loop
# -----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    start_time = time.time()
    bbox = detect_metal_surface(frame)

    if bbox is not None:
        x, y, w, h = bbox
        roi = frame[y:y+h, x:x+w]
        img_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        input_tensor = transform(img_rgb).unsqueeze(0).to(device)

        # Inference
        with torch.no_grad():
            output = model(input_tensor)
            probs = torch.nn.functional.softmax(output, dim=1)[0]
            pred_label = torch.argmax(probs).item()
            confidence = probs[pred_label].item() * 100

        # Grad-CAM
        cam = gradcam(input_tensor, class_idx=pred_label)
        cam_resized = cv2.resize(cam, (w, h))
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(roi, 0.5, heatmap, 0.5, 0)
        frame[y:y+h, x:x+w] = overlay

        # Draw ROI rectangle
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        defect_text = f"Defect: {class_names[pred_label]}"
    else:
        # No metal detected → mark as No Defect
        confidence = 0.0
        defect_text = "Defect: No Defect"

    # Performance metrics
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time + 1e-8)
    latency = (curr_time - start_time) * 1000
    prev_time = curr_time

    # Display all info on frame
    cv2.putText(frame, defect_text, (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    cv2.putText(frame, f"Confidence: {confidence:.1f}%", (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, frame.shape[0]-60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Latency: {latency:.1f} ms", (10, frame.shape[0]-30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 150, 100), 2)

    cv2.imshow("Metal Defect Detection (Grad-CAM)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
