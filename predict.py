from ultralytics import YOLO
import os
import cv2
import csv


#  Load Models

models = {
    "brain": YOLO("path/to/runs/best.pt"),
    "lung": YOLO("path/to/runs/best.pt"),
    "breast": YOLO("path/to/runs/best.pt"),
    "skin": YOLO("path/to/runs/best.pt")
}

#  Risk Level

def get_risk_level(conf):
    if conf >= 0.7:
        return "High Risk"
    elif conf >= 0.4:
        return "Medium Risk"
    else:
        return "Low Risk"


#  Recommendation

def get_recommendation(cancer_type, risk):

    if cancer_type == "uncertain":
        return "The result is uncertain. Please consult a specialist or upload a clearer image."

    if risk == "High Risk":
        return f"High probability of {cancer_type} cancer. Immediate medical consultation is strongly recommended."

    elif risk == "Medium Risk":
        return f"Possible signs of {cancer_type} cancer. Further medical tests are recommended."

    else:
        return "Low risk detected. Regular monitoring is advised."


#  Overlay Function

def draw_info_on_image(image, cancer_type, confidence, risk, recommendation):

    # match color with danger  
    if risk == "High Risk":
        color = (0, 0, 255)
    elif risk == "Medium Risk":
        color = (0, 255, 255)
    else:
        color = (0, 255, 0)

    # Transparent Background
    overlay = image.copy()
    cv2.rectangle(overlay, (10, 10), (650, 160), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.5, image, 0.5, 0)

    #recommendations
    cv2.putText(image, f"Cancer: {cancer_type}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.putText(image, f"Confidence: {int(confidence * 100)}%", (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.putText(image, f"Risk Level: {risk}", (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # Recommendation
    cv2.putText(image, "Advice:", (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    cv2.putText(image, recommendation[:80], (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return image


#  MAIN FUNCTION

def predict_image(image_path):

    if not os.path.exists(image_path):
        return {"error": "Image not found"}

    results_list = []

  
    # Run all models
   
    for name, model in models.items():
        r = model.predict(source=image_path, conf=0.25, verbose=False)
        boxes = r[0].boxes

        if boxes is not None and len(boxes) > 0:
            conf = boxes.conf.max().item()
            results_list.append({
                "model": name,
                "confidence": float(conf),
                "result": r[0]
            })


    # UNCERTAINTY MODE
    
    if len(results_list) == 0:
        return {
            "cancer_type": "uncertain",
            "confidence": 0.0,
            "risk_level": "Unknown",
            "recommendation": get_recommendation("uncertain", "Low Risk"),
            "top2": []
        }

    # Sort results
    results_list = sorted(results_list, key=lambda x: x["confidence"], reverse=True)

    best = results_list[0]
    second = results_list[1] if len(results_list) > 1 else None

    best_conf = best["confidence"]
    risk = get_risk_level(best_conf)

   
    # LOW CONFIDENCE MODE
    
    if best_conf < 0.4:
        return {
            "cancer_type": "uncertain",
            "confidence": round(best_conf, 3),
            "risk_level": "Low Risk",
            "recommendation": get_recommendation("uncertain", "Low Risk"),
            "top2": [
                {"model": best["model"], "confidence": round(best_conf, 3)},
                {"model": second["model"] if second else None,
                 "confidence": round(second["confidence"], 3) if second else 0}
            ]
        }

   
    # NORMAL CASE + VISUALIZATION
  

    image = cv2.imread(image_path)

    annotated = best["result"].plot()

    final_img = draw_info_on_image(
        annotated,
        best["model"],
        best_conf,
        risk,
        get_recommendation(best["model"], risk)
    )

    output_path = "output.jpg"
    cv2.imwrite(output_path, final_img)

    return {
        "cancer_type": best["model"],
        "confidence": round(best_conf, 3),
        "risk_level": risk,
        "recommendation": get_recommendation(best["model"], risk),
        "output_image": output_path,
        "top2": [
            {"model": best["model"], "confidence": round(best_conf, 3)},
            {"model": second["model"] if second else None,
             "confidence": round(second["confidence"], 3) if second else 0}
        ]
    }


#  TESTING MULTIPLE IMAGES


if __name__ == "__main__":

    folder_path = "path to/file choosen for test/images"

    if not os.path.exists(folder_path):
        print(" Folder not found")
        exit()

    all_results = []

    for img_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, img_name)

        # check if photo  
        if not image_path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif")):
            continue

        print(f"\n===== Testing: {img_name} =====")

        result = predict_image(image_path)

        print(result)

        # save at list
        all_results.append({
            "image": img_name,
            "cancer_type": result.get("cancer_type"),
            "confidence": result.get("confidence"),
            "risk_level": result.get("risk_level")
        })

   
    #  SAVE TO CSV
   
    with open("results.csv", "w", newline="") as file:
        writer = csv.writer(file)

        # headers
        writer.writerow(["image", "cancer_type", "confidence", "risk_level"])

        # data
        for r in all_results:
            writer.writerow([
                r["image"],
                r["cancer_type"],
                r["confidence"],
                r["risk_level"]
            ])

    print("\n Results saved to results.csv")