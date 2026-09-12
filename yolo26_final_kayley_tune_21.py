# HYPERPARAMETER TUNING

from ultralytics import YOLO
from pathlib import Path
import time

# can use the non-augmented set first for cleaner signal, or swap to the augmented one if you prefer.
# DATA_YAML = Path("/content/d1d2_aug_train_only/data.yaml")
DATA_YAML = Path("d1d2_stratified/data.yaml")

assert DATA_YAML.exists(), f"Missing data.yaml: {DATA_YAML}"

# model = YOLO("yolo26n.pt")

start = time.time()


model = YOLO("yolo26n.pt")

tune_results = model.tune(
    data=str(DATA_YAML),
    epochs=20,
    iterations=100, 
    freeze=21,
    imgsz=640,
    patience=10,
    optimizer="auto",
    workers=4,
    batch=16,
    project="tuning_results",
    name="tune_yolo26n_21_results_v2",
    resume = True,
    plots=False,
    save=False,
    val=True,
    verbose=False
)

elapsed_min = (time.time() - start) / 60
print(f"Tuning finished in {elapsed_min:.1f} minutes")
print("Results saved under: tuning_results/tune_yolo26n_21_results_v2")

# final_model = YOLO("yolo26s.pt")

# final_model.train(
#     data="d1d2_aug_train_only/data.yaml",
#     epochs=50,
#     project="runs/detect",
#     name="freeze22",
#     freeze = 22 # max is 23
# )

