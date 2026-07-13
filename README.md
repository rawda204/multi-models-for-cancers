<div align="center">

#  Multi-Cancer Detection System using YOLOv11n

**AI-Powered Computer-Aided Diagnosis Platform for Multi-Cancer Screening**

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![YOLOv11n](https://img.shields.io/badge/YOLO-v11n-success?logo=yolo&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Status](https://img.shields.io/badge/Status-Graduation%20Project-brightgreen)
![License](https://img.shields.io/badge/License-Academic-orange)

[Overview](#-overview) •
[Features](#-features) •
[Architecture](#-system-architecture) •
[Installation](#-installation) •
[API](#-rest-api) •
[Roadmap](#-future-work)

</div>

---

## Overview

The **Multi-Cancer Detection System** is an AI-based medical image analysis platform developed as a graduation project. It uses the **Ultralytics YOLOv11n** object detection framework to automatically detect and classify multiple cancer types from medical images.

Instead of relying on a single generalized model, the system employs **multiple specialized YOLOv8 models**, each trained exclusively for one cancer type. During inference, all models analyze the uploaded medical image in parallel, and the prediction with the **highest confidence score** is selected as the final diagnosis candidate.

**Currently supported cancer types:**

| Type | Icon |
|---|---|
| Brain Cancer | 
| Lung Cancer | 
| Breast Cancer | 
| Skin Cancer | 

---

##  Project Objectives

- Detect multiple cancer types automatically from medical imaging data
- Improve prediction reliability through cross-model confidence comparison
- Provide interpretable, transparent AI predictions
- Support healthcare professionals with AI-assisted diagnosis
- Integrate seamlessly with a backend service and web application

---

## Research Contribution

This project investigates and compares two distinct AI architectures:

### Approach A — Multi-Model Architecture
A dedicated YOLOv11n model is trained independently for each cancer type.

**Advantages:** specialized learning · higher flexibility · independent optimization · easier maintenance

### Approach B — Unified Multi-Class Model
A single YOLO model is trained to classify all supported cancer types simultaneously.

Both approaches are evaluated and compared using: **Precision · Recall · mAP · Inference Time · Computational Complexity · Overall Diagnostic Performance**

---

##  Features

| Feature | Status |
|---|:---:|
| Multi-Cancer Detection | ✅ |
| YOLOv11n Object Detection | ✅ |
| Independent Cancer Models | ✅ |
| Confidence Scoring | ✅ |
| Top-2 Predictions | ✅ |
| Uncertainty Mode | ✅ |
| Risk Level Assessment | ✅ |
| Automatic Recommendation | ✅ |
| Bounding Box Visualization | ✅ |
| Confidence Visualization | ✅ |
| Annotated Output Images | ✅ |
| Batch Image Testing | ✅ |
| JSON Prediction Output | ✅ |
| Backend API Ready | ✅ |

---

##  System Architecture

```
                        User
                          │
                          ▼
                Upload Medical Image
                          │
                          ▼
                  Backend Server
                          │
                          ▼
               AI Prediction Module
                          │
         ┌────────────────┼────────────────┬────────────────┐
         ▼                ▼                ▼                ▼
    Brain Model      Lung Model       Breast Model      Skin Model
         │                │                │                │
         └────────────────┴────────────────┴────────────────┘
                          │
                          ▼
                Confidence Comparison
                          │
                          ▼
              Highest Confidence Result
                          │
                          ▼
         Risk Assessment + Recommendation
                          │
                          ▼
                    JSON Response
                          │
                          ▼
                  Web Application
```

---

##  Project Structure

```
AI/
├── models/
│   ├── brain_best.pt
│   ├── lung_best.pt
│   ├── breast_best.pt
│   └── skin_best.pt
│
├── predict.py
├── api.py
├── requirements.txt
├── test_images/
├── output/
└── README.md
```

---

##  Datasets

Four independent medical imaging datasets were used for training and evaluation.

| Cancer Type | Classes |
|---|---|
| **Brain** | Glioma, Meningioma, Pituitary |
| **Lung** | Adenocarcinoma, Benign Cases, Large Cell Carcinoma, Normal Cases, Squamous Cell Carcinoma |
| **Breast** | Benign, Malignant |
| **Skin** | Actinic Keratosis, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanocytic Nevus, Melanoma, Squamous Cell Carcinoma, Vascular Lesion |



---

##  Training Configuration

| Parameter | Value |
|---|---|
| Framework | Ultralytics YOLO11n |
| Base Model | YOLOv11n |
| Epochs | 100 |
| Batch Size | 8 |
| Image Size | 640 × 640 |
| Device | CPU |
| Transfer Learning | Enabled |

---

##  AI Prediction Pipeline

1. Load all trained YOLOv8 models
2. Receive an uploaded medical image
3. Run inference using all four models
4. Extract confidence scores
5. Compare all predictions
6. Select the highest-confidence prediction
7. Determine the risk level
8. Generate a medical recommendation
9. Save the annotated output image
10. Return structured JSON results

---

##  Confidence-Based Decision Making

The system compares predictions from all specialized models, and the model with the **highest confidence score** becomes the final prediction — increasing reliability and minimizing ambiguous results.

---

##  Uncertainty Mode

To improve robustness, predictions are marked **Uncertain** when:

- No abnormalities are detected, **or**
- The highest confidence score falls below the predefined threshold

This prevents the system from returning unreliable predictions.

---

##  Risk Assessment

| Confidence Score | Risk Level |
|---|---|
| ≥ 0.70 |  High Risk |
| 0.40 – 0.69 |  Medium Risk |
| < 0.40 |  Low Risk |

---

##  Recommendation System

Recommendations are generated automatically based on detected cancer type and risk level:

| Risk Level | Recommendation |
|---|---|
| **High Risk** | Immediate medical consultation is strongly recommended. |
| **Medium Risk** | Further clinical examination is recommended. |
| **Low Risk** | Regular monitoring is advised. |

---

##  Output Example

```json
{
  "cancer_type": "brain",
  "confidence": 0.91,
  "risk_level": "High Risk",
  "recommendation": "Immediate medical consultation is strongly recommended.",
  "top2": [
    { "model": "brain", "confidence": 0.91 },
    { "model": "lung", "confidence": 0.67 }
  ]
}
```

---

##  REST API

**Endpoint**

```http
POST /predict
```

**Input:** Medical Image

**Output:**
- Cancer Type
- Confidence Score
- Risk Level
- Recommendation
- Top-2 Predictions
- Annotated Image

---

##  Installation

```bash
# Clone the repository
git clone https://github.com/rawda204/multi-models-cancers.git
cd AI


##  Technologies Used

Python · Ultralytics YOLOv8 · PyTorch · OpenCV · NumPy · FastAPI · JSON · Git · GitHub

---

## 📈 Future Work

- GPU-based training
- Larger medical datasets
- Explainable AI (Grad-CAM)
- Cloud deployment
- Mobile application support
- Clinical validation
- Unified YOLO model optimization
- Real-time diagnosis

---

##  Authors

**Graduation Project Team**
Faculty of Engineering 
Department of Electronics and Communications 

---

##  Disclaimer

This project is intended **solely for educational and research purposes**. The generated predictions are designed to assist healthcare professionals and should **not** be considered a substitute for professional medical diagnosis or clinical decision-making.

---

##  License

This project is released for academic and educational use.
