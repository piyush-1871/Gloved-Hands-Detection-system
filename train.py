from ultralytics import YOLO
# Load a YOLOv8 model 
model = YOLO("yolov8s.pt")

#Train with augmentation + early stopping
model.train(
    data= 'data.yaml',
    epochs = 100,
    imgsz = 640,
    batch = 16,
    name = "glove_detector",
    project = ".",
    patience = 15,
    augment = True,
    hsv_h = 0.015,
    hsv_s = 0.7,
    hsv_v = 0.4,
    degrees = 10,
    scale = 0.5,
    shear = 0.1,
    flipud = 0.5,
    fliplr = 0.5,
    mosaic = 1.0,
    mixup = 0.2
)