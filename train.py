import os
import shutil
import torch
from ultralytics import YOLO

MODE       = "train"
IMAGE_PATH = r"C:\Rawda\multi_modeldataset\BUSI\test\benign (27).jpg"
EPOCHS     = 100
BATCH_SIZE = 8
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

ALL_CANCERS = {
    "breast": {
        "yaml":    "path/to/dataset.yaml" ,
        "classes": ["benign", "malignant"],
    },
    "lung": {
        "yaml":    "path/to/dataset.yaml",
        "classes": ["adenocarcinoma", "Benign cases", "large cell carcinoma", "Normal cases", "squamous cell carcinoma"],
    },
    "skin": {
        "yaml":     "path/to/dataset.yaml",
        "classes": ["Actinic keratosis", "Basal cell carcinoma", "Benign keratosis", "Dermatofibroma",
                    "Melanocytic nevus", "Melanoma", "Squamous cell carcinoma", "Vascular lesion"],
    },
    "brain": {
        "yaml":     "path/to/dataset.yaml",
        "classes": ["Glioma", "Meningioma", "Pituitary"],
    },
}

os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

if MODE == "train":
    for cancer_type, info in ALL_CANCERS.items():
        print(f"\n{'='*50}")
        print(f"  Training: {cancer_type.upper()}")
        print(f"{'='*50}")

        model = YOLO("yolo26n.pt")     

        model.train(
            data    = info["yaml"],
            epochs  = EPOCHS,
            batch   = BATCH_SIZE,
            imgsz   = 640,
            device  = DEVICE,
            project = "runs",
            name    = cancer_type,
        )

        best_pt = f"runs/{cancer_type}/weights/best.pt"
        if os.path.exists(best_pt):
            shutil.copy(best_pt, f"models/{cancer_type}_yolo26.pt")   
            print(f" {cancer_type} model saved → models/{cancer_type}_yolo26.pt")

    print("\n All models trained!")

if MODE == "predict":
    for cancer_type, info in ALL_CANCERS.items():
        model_path = f"models/{cancer_type}_yolo26.pt" 

        if not os.path.exists(model_path):
            print(f"  {cancer_type} model not found, skipping")
            continue

        model   = YOLO(model_path)
        results = model.predict(
            source  = IMAGE_PATH,
            conf    = 0.25,
            imgsz   = 640,
            device  = DEVICE,
            save    = True,
            project = "results",
            name    = cancer_type,
        )

        print(f"\n {cancer_type.upper()}:")
        found = False
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf   = float(box.conf[0])
                print(f"     {info['classes'][cls_id]}  ({conf:.2%})")
                found = True
        if not found:
            print("    No abnormalities detected")