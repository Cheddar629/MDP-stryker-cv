from roboflow import Roboflow
from ultralytics import YOLO
import os, sys
env_bin = os.path.dirname(sys.executable)   # .../yolo-env/bin
os.environ["PATH"] = env_bin + ":" + os.environ.get("PATH", "")


final_model = YOLO("yolo26s.pt")

final_model.train(
    data="../combined_all_stratified/data.yaml",
    epochs=100,
    project="runs/detect",
    name="expanded_dataset_fixed_boxes_10_08",
    freeze = 0,
)

