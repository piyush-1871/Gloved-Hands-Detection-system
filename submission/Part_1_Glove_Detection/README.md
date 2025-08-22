# Gloved vs Ungloved Hand Detection

## Dataset
- Source: [Gloves and bare_hands Dataset] + custom labeled images with labelImg
- Classes: gloved_hand, bare_hand

## Model
- YOLOv8l (Ultralytics), fine-tuned on custom dataset
- Trained for 100 epochs, img size 640

## Preprocessing & Training
- Data split: 80% train, 20% val
- Augmentations: flip, brightness, rotation
- Labelling: Labelling done on a custom dataset using labelImg.
- Training: Fine tuning done on yolov8l.pt on colab notebook for speed.
- Best weights: best.pt

## Challenges
- Hard to detect partially covered hands
- Low-light images reduce confidence
- takes time to train to cpu

## How to Run
1. python -m venv env
2. cd env/Scripts
3. activate
4. cd ../..
5. pip install -r requirements.txt
6. python .\detection_script.py --input .\test_images\ --output .\output\ --logs .\logs\ --weights .\best.pt --confidence 0.3