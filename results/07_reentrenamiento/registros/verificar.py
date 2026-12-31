"""val_loss y MAE del modelo final guardado, sobre toda la validación interna, frente a su historial."""
import importlib
import json
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
sys.path.insert(0, sys.argv[1]); n = int(sys.argv[2])
t = importlib.import_module("src.06_training"); t.setup_gpu()
cfg = t.load_experiment_config(n); d = t.get_experiment_output_dir(n)
cfg.SEGMENTS_FOLDER = t.ruta_del_proyecto(cfg.SEGMENTS_FOLDER, t.PROJECT_ROOT)
df = pd.read_csv(getattr(cfg, "DATASET_PATH", t.TRAINING_CSV)); df = df[df.boneage.between(*cfg.AGE_RANGE)]
if getattr(cfg, "MAX_SAMPLES", None): df = df.sample(n=min(cfg.MAX_SAMPLES, len(df)), random_state=42).reset_index(drop=True)
_, val = t.train_test_split(df, test_size=cfg.TEST_SPLIT, random_state=42)
m = tf.keras.models.load_model(f"{d}/models/fusion_model", custom_objects=t.LOSS_MAP)
gen = t.fusion_data_generator(val, cfg); lotes = int(np.ceil(len(val) / cfg.BATCH_SIZE)); p, y = [], []
for _ in range(lotes):
    x, b = next(gen); p.append(m.predict_on_batch(x).ravel()); y.append(b)
p, y = np.concatenate(p), np.concatenate(y)
loss = float(t.LOSS_MAP[cfg.LOSS_FUNCTION_NAME](tf.constant(y), tf.constant(p)))
print(f"VERIF exp {n}: n={len(y)} val_loss={loss:.4f} mae={np.abs(p - y).mean():.3f}")
for f in ("fusion_history", "fusion_ft"):
    with open(f"{d}/training_history/{f}.json") as fh:
        h = json.load(fh)["history"]
    print("VERIF", f, "val_loss", [round(v, 4) for v in h["val_loss"]], "val_mae", [round(v, 2) for v in h["val_mae"]])
