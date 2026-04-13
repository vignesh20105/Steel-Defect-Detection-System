# 🔩 Steel Surface Defect Detection System

A deep learning-based system that detects and classifies surface defects on metal/steel parts using two models — a **Custom CNN** (for Raspberry Pi) and a fine-tuned **ResNet-18** (for real-time PC webcam detection) — both powered by **Grad-CAM** visualization.

---

## 📌 Project Overview

This project provides two pipelines for metal surface defect detection:

1. **PC / Laptop Pipeline** — Uses a fine-tuned ResNet-18 with live webcam feed and real-time Grad-CAM heatmap overlay
2. **Raspberry Pi Pipeline** — Uses a lightweight Custom CNN trained from scratch for single-image classification on CPU

Both pipelines classify defects from the **NEU Metal Surface Defects Dataset** and visually highlight the defective region using Grad-CAM.

---

## 🎯 Defect Classes

| Class | Description |
|-------|-------------|
| `Crazing` | Network of fine cracks on the surface |
| `Inclusion` | Foreign material embedded in the metal |
| `Patches` | Irregular discolored surface patches |
| `Pitted Surface` | Small pits or holes on the surface |
| `Rolled-in Scale` | Scale pressed into the surface during rolling |
| `Scratches` | Linear marks or grooves on the surface |

---

## 🖼️ Sample Results

### Detected Defect with Grad-CAM Heatmap
![Detected](detected.png)

### Predicted Output
![Predicted](predicted.png)

### Confusion Matrix (Test Set)
![Confusion Matrix](confusion%20matrix.png)

---

## 🗂️ Project Structure

```
Steel Defect Detection System/
├── README.md
├── requirements.txt
├── training code.py          # Train Custom CNN + Grad-CAM + Confusion Matrix
├── ficode.py                 # Real-time webcam detection using ResNet-18 (PC)
├── pi code.py                # Single image classification using Custom CNN (Raspberry Pi)
├── custom_cnn_metal.pth      # Trained Custom CNN weights (~98 MB)
├── resnet18_metal.pth        # Fine-tuned ResNet-18 weights (~43 MB)
├── confusion matrix.png      # Confusion matrix on test set
├── detected.png              # Sample detection output
├── predicted.png             # Sample prediction visualization
├── Sample_Images/            # Sample defect images for testing
└── NEU Metal Surface Defects Data/   # Dataset (not uploaded to GitHub)
    ├── train/
    ├── valid/
    └── test/
```

---

## 🧠 Model Details

### Model 1 — Custom CNN (`training code.py` → `pi code.py`)
| Property | Value |
|----------|-------|
| Architecture | Custom CNN (built from scratch) |
| Layers | 3 Conv Blocks + 2 FC Layers |
| Input Size | 224 × 224 |
| Optimizer | Adam (lr=0.001) |
| Loss | CrossEntropyLoss |
| Epochs | 10 |
| Target Device | Raspberry Pi (CPU) |
| Grad-CAM Layer | `model.features[8]` |

### Model 2 — ResNet-18 (`ficode.py`)
| Property | Value |
|----------|-------|
| Architecture | ResNet-18 (pretrained on ImageNet) |
| Fine-tuned For | 6 defect classes |
| Input Size | 224 × 224 |
| Target Device | PC / Laptop (GPU/CPU) |
| Grad-CAM Layer | `model.layer4[1].conv2` |

---

## ⚙️ How It Works

### PC Webcam Pipeline (`ficode.py`)
```
Webcam Frame
     ↓
Metal Surface Detection (OpenCV thresholding + contour detection)
     ↓
Crop ROI → Preprocess (Resize 224×224, Normalize)
     ↓
ResNet-18 Inference → Defect Class + Confidence %
     ↓
Grad-CAM Heatmap Generation
     ↓
Overlay on Frame → Display with FPS & Latency
```

### Raspberry Pi Pipeline (`pi code.py`)
```
Single Image Input (.bmp / .png / .jpg)
     ↓
Preprocess (Resize 224×224, Normalize)
     ↓
Custom CNN Inference → Defect Class + Confidence %
     ↓
Grad-CAM Heatmap
     ↓
Display Side-by-Side (Original | Grad-CAM Overlay)
```

---

## 🚀 Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/steel-defect-detection.git
cd steel-defect-detection
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Real-Time Webcam Detection (PC)
```bash
python ficode.py
```
> Press **`q`** to quit the webcam window.

### 4. Run Single Image Classification (Raspberry Pi)
```bash
python "pi code.py"
```
> Edit `IMAGE_TO_TEST` variable in `pi code.py` to point to your image file.

### 5. Train the Custom CNN
```bash
python "training code.py"
```
> Update `data_dir` in `training code.py` to your local dataset path before running.

---

## 📦 Requirements

See `requirements.txt` for full list. Main dependencies:

- Python 3.8+
- PyTorch + Torchvision
- OpenCV
- Matplotlib
- scikit-learn
- grad-cam

---

## 📁 Dataset

This project uses the **NEU Metal Surface Defects Dataset**.

🔗 [Download from Kaggle](https://www.kaggle.com/datasets/fantacher/neu-metal-surface-defects-data)

After downloading, organize as:
```
NEU Metal Surface Defects Data/
├── train/
├── valid/
└── test/
```

---

## 📊 Performance

- Evaluated on test set using confusion matrix
- Grad-CAM used for model explainability on both pipelines
- See `confusion matrix.png` for class-wise results

---

## 👨‍💻 Author

Vignesh Kumar P
Department of Automation and Robotics
Amrita Vishwa Vidyapeetham

---

## 📄 License

This project is for academic and educational use only.
