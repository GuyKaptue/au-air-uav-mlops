#!/usr/bin/env python3
"""Quick directional signal experiments for class imbalance (CPU, few epochs).

Compares baseline (inverse_frequency weights) vs focal loss vs stronger augmentation
on val_macro_f1 to pick a winning strategy for full training.
"""
from __future__ import annotations

import copy, json, time, hashlib
from datetime import UTC, datetime
from pathlib import Path
import torch

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO / "src") not in __import__("sys").path:
    __import__("sys").path.insert(0, str(_REPO / "src"))

from uav_mlops.data.processed import load_dataset_manifest, load_split
from uav_mlops.training.train import run_training
from uav_mlops.models.model_factory import build_model
from uav_mlops.utils.config import load_named
from uav_mlops.utils.reproducibility import environment_info

CLASSES = load_named("dataset")["dataset"]["classes"]

processed = _REPO / "data" / "processed"
manifest = load_dataset_manifest(processed)

base_model_cfg = copy.deepcopy(load_named("model")["model"])
base_model_cfg["pretrained"] = False

base_train_cfg = copy.deepcopy(load_named("train")["train"])
base_train_cfg.update(epochs=5, batch_size=64, device="cpu", mlflow={"enabled": False})
base_train_cfg["early_stopping"] = {"metric": "val_macro_f1", "patience": 0, "min_delta": 0.0}

out_root = Path("outputs/experiments/quick_signal")
out_root.mkdir(parents=True, exist_ok=True)

def add(exp_id, train_cfg, model_cfg=None):
    model_cfg = copy.deepcopy(model_cfg or base_model_cfg)
    model_cfg["num_classes"] = len(CLASSES)
    model_cfg["input_size"] = int(load_dataset_manifest(processed)["crop"]["size"])
    model_cfg["pretrained"] = False
    t0=time.perf_counter()
    try:
        report = run_training(train_cfg, model_cfg, processed, out_root/exp_id, tracker=None, resume=False)
        dur=time.perf_counter()-t0
        err=None
    except Exception as exc:
        dur=time.perf_counter()-t0
        report={"error":repr(exc)}; err=str(exc)
    val=report.get("val",{}); test=report.get("test",{})
    rec={"id":exp_id,"val_macro_f1":val.get("macro_f1"),"test_macro_f1":test.get("macro_f1"),
         "test_acc":test.get("accuracy"),"duration_s":round(dur,1),"error":err,
         "val_status":report.get("val_status")}
    print(f"{exp_id}: val_macro_f1={rec['val_macro_f1']} test_macro_f1={rec['test_macro_f1']} "
          f"test_acc={rec['test_acc']} err={err} ({dur:.0f}s)")
    return rec

results=[]
results.append(add("baseline_inverse_freq", copy.deepcopy(base_train_cfg)))

cfg=copy.deepcopy(base_train_cfg); cfg["class_weights"]="none"; cfg["loss"]={"name":"focal","gamma":2.0}
results.append(add("focal_gamma2", cfg))

cfg=copy.deepcopy(base_train_cfg)
cfg["augment"]={"horizontal_flip":0.5,"brightness":0.3,"contrast":0.2,"gaussian_noise_std":0.02,"motion_blur_prob":0.2}
results.append(add("strong_aug", cfg))

out=out_root/"signal.json"
out.write_text(json.dumps({"created_at":datetime.now(UTC).isoformat(),"results":results},indent=2,default=str))
print("\nWrote",out)
