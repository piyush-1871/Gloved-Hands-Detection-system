import argparse
import os
import json
import cv2
import logging
from ultralytics import YOLO

# Setup logging
logging.basicConfig(
    level=logging.INFO,  # Change to DEBUG for more detail
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def run_inference(weights, input_folder, output_folder, log_folder, conf_threshold=0.25):
    logger.info("Starting inference...")
    logger.info(f"Loading model from: {weights}")

    os.makedirs(output_folder, exist_ok=True)
    os.makedirs(log_folder, exist_ok=True)

    # Load model
    model = YOLO(weights)
    logger.info("Model loaded successfully.")

    # Iterate images
    images = [f for f in os.listdir(input_folder) if f.lower().endswith(".jpg")]
    logger.info(f"Found {len(images)} images in {input_folder}")

    for idx, filename in enumerate(images, 1):
        img_path = os.path.join(input_folder, filename)
        logger.info(f"[{idx}/{len(images)}] Processing {filename}")

        try:
            results = model.predict(img_path, conf=conf_threshold)
        except Exception as e:
            logger.error(f"Prediction failed for {filename}: {e}")
            continue

        detections = []
        img = cv2.imread(img_path)

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                label = model.names[cls_id]
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                detections.append({
                    "label": label,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2]
                })

                # Draw bounding box
                cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
                cv2.putText(img, f"{label} {conf:.2f}", (x1, y1-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

        # Save annotated image
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, img)
        logger.info(f"Saved annotated image to {output_path}")

        # Save JSON log
        log_path = os.path.join(log_folder, filename.replace(".jpg", ".json"))
        with open(log_path, "w") as f:
            json.dump({"filename": filename, "detections": detections}, f, indent=2)
        logger.info(f"Saved detection log to {log_path}")

    logger.info("Inference complete.")

if __name__ == "__main__":  
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Path to input folder")
    parser.add_argument("--output", type=str, default="output", help="Path to output folder")
    parser.add_argument("--logs", type=str, default="logs", help="Path to logs folder")
    parser.add_argument("--weights", type=str, default="./best.pt", help="Model weights")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence threshold")
    args = parser.parse_args()

    run_inference(args.weights, args.input, args.output, args.logs, args.confidence)
