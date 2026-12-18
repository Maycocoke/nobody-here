"""Export a single-class (COCO person) YOLOv8n 320x320 TFLite model for NobodyHere.

Usage:
    uv run --python 3.11 --with ultralytics --with "tensorflow==2.19.0" \
        --with "tf_keras==2.19.0" --with "onnx2tf>=1.26.3,<1.29.0" \
        --with "onnx>=1.12.0,<2.0.0" --with onnxruntime --with onnxslim \
        --with sng4onnx --with onnx_graphsurgeon --with "ai-edge-litert>=1.2.0,<1.4.0" \
        python tools/export_person_yolo.py
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from PIL import Image
import torch.nn as nn
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "app/src/main/assets/SpatialML/banana/model/person_yolov8n_320.tflite"
POSE_IMG = ROOT / "app/src/debug/assets/demo/bananamr-pose.jpg"
EMPTY_IMG = ROOT / "app/src/debug/assets/demo/bananamr-empty.jpg"
IMG_SIZE = 320


def export_model() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        weights_src = os.environ.get("YOLO_WEIGHTS")
        weights_path = tmp_dir / "yolov8n.pt"
        if weights_src and Path(weights_src).exists():
            shutil.copy2(weights_src, weights_path)

        old_cwd = Path.cwd()
        os.chdir(tmp_dir)
        try:
            # Provide local calibration sample data in cwd so onnx2tf doesn't fetch from GitHub.
            calib_npy = tmp_dir / "calibration_image_sample_data_20x128x128x3_float32.npy"
            rng = np.random.default_rng(42)
            np.save(calib_npy, rng.random((20, 128, 128, 3), dtype=np.float32))

            yolo = YOLO(str(weights_path))
            # Prune the COCO 80-class classification head down to class 0 (person) only.
            det = yolo.model.model[-1]
            for seq in det.cv3:
                old = seq[-1]
                new = nn.Conv2d(
                    old.in_channels,
                    1,
                    old.kernel_size,
                    old.stride,
                    old.padding,
                    bias=old.bias is not None,
                )
                new.weight.data.copy_(old.weight.data[:1])
                if old.bias is not None:
                    new.bias.data.copy_(old.bias.data[:1])
                seq[-1] = new
            det.nc = 1
            det.no = 1 + det.reg_max * 4
            yolo.model.nc = 1
            yolo.model.names = {0: "person"}

            saved_dir = Path(yolo.export(format="saved_model", imgsz=IMG_SIZE))
            fp16_tflite = saved_dir / "yolov8n_float16.tflite"
            assert fp16_tflite.is_file(), f"Missing expected TFLite output at {fp16_tflite}"
            OUTPUT.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp16_tflite, OUTPUT)
            print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size / (1024 * 1024):.2f} MB)")
        finally:
            os.chdir(old_cwd)


def verify_model() -> None:
    interp = Interpreter(model_path=str(OUTPUT))
    interp.allocate_tensors()
    in_details = interp.get_input_details()
    out_details = interp.get_output_details()
    print("Input details:", in_details)
    print("Output details:", out_details)
    assert list(in_details[0]["shape"]) == [1, IMG_SIZE, IMG_SIZE, 3]
    assert list(out_details[0]["shape"]) == [1, 5, 2100]
    ops = {op["op_name"] for op in interp._get_ops_details()}
    print("TFLite ops:", sorted(ops))
    assert not any("FLEX" in op or "CUSTOM" in op for op in ops), f"Unsupported ops: {ops}"

    def run_image(path: Path) -> np.ndarray:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0)[None, ...]
        interp.set_tensor(in_details[0]["index"], arr)
        interp.invoke()
        return interp.get_tensor(out_details[0]["index"])[0]  # [5, 2100], pixel coords [0, 320]

    pose_out = run_image(POSE_IMG)
    pose_scores = pose_out[4]
    best_idx = int(np.argmax(pose_scores))
    best_box = pose_out[:, best_idx]
    print(f"Pose image: count>=0.35={int(np.sum(pose_scores >= 0.35))}, best={best_box.tolist()}")
    assert best_box[4] > 0.6, f"Expected person score > 0.6 on pose image, got {best_box[4]}"
    assert 0.0 <= best_box[0] <= IMG_SIZE and 0.0 <= best_box[1] <= IMG_SIZE
    assert 0.0 < best_box[2] <= IMG_SIZE and 0.0 < best_box[3] <= IMG_SIZE

    empty_out = run_image(EMPTY_IMG)
    empty_scores = empty_out[4]
    print(f"Empty image: count>=0.35={int(np.sum(empty_scores >= 0.35))}, max={float(np.max(empty_scores)):.6f}")
    assert int(np.sum(empty_scores >= 0.35)) == 0, "Expected 0 detections on empty image"


if __name__ == "__main__":
    export_model()
    verify_model()
