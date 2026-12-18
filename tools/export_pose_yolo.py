"""Export a YOLOv8n-pose 320x320 TFLite model (17 COCO keypoints) for NobodyHere.

Usage:
    uv run --python 3.11 --with ultralytics --with "tensorflow==2.19.0" \
        --with "tf_keras==2.19.0" --with "onnx2tf>=1.26.3,<1.29.0" \
        --with "onnx>=1.12.0,<2.0.0" --with onnxruntime --with onnxslim \
        --with sng4onnx --with onnx_graphsurgeon --with "ai-edge-litert>=1.2.0,<1.4.0" \
        python tools/export_pose_yolo.py
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "app/src/main/assets/SpatialML/banana/model/person_yolov8n_pose_320.tflite"
OLD_OUTPUT = ROOT / "app/src/main/assets/SpatialML/banana/model/person_yolov8n_320.tflite"
POSE_IMG = ROOT / "app/src/debug/assets/demo/bananamr-pose.jpg"
EMPTY_IMG = ROOT / "app/src/debug/assets/demo/bananamr-empty.jpg"
IMG_SIZE = 320


def export_model() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        weights_src = os.environ.get("YOLO_POSE_WEIGHTS")
        weights_path = tmp_dir / "yolov8n-pose.pt"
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
            saved_dir = Path(yolo.export(format="saved_model", imgsz=IMG_SIZE))
            fp16_tflite = saved_dir / "yolov8n-pose_float16.tflite"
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
    assert list(out_details[0]["shape"]) == [1, 56, 2100]
    ops = {op["op_name"] for op in interp._get_ops_details()}
    print("TFLite ops:", sorted(ops))
    assert not any("FLEX" in op or "CUSTOM" in op for op in ops), f"Unsupported ops: {ops}"

    def run_image(path: Path) -> np.ndarray:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0)[None, ...]
        interp.set_tensor(in_details[0]["index"], arr)
        interp.invoke()
        return interp.get_tensor(out_details[0]["index"])[0]  # [56, 2100], pixel coords [0, 320]

    pose_out = run_image(POSE_IMG)
    pose_scores = pose_out[4]
    best_idx = int(np.argmax(pose_scores))
    best_score = float(pose_scores[best_idx])
    print(f"bananamr-pose.jpg max score: {best_score:.4f} at anchor {best_idx}")
    assert best_score > 0.6, f"Expected pose score > 0.6, got {best_score}"

    for kp_idx, name in [(0, "nose"), (5, "left_shoulder"), (6, "right_shoulder"), (11, "left_hip"), (12, "right_hip")]:
        kx = float(pose_out[5 + kp_idx * 3, best_idx])
        ky = float(pose_out[5 + kp_idx * 3 + 1, best_idx])
        kc = float(pose_out[5 + kp_idx * 3 + 2, best_idx])
        print(f"  kp[{kp_idx}] {name}: ({kx:.1f}, {ky:.1f}) conf={kc:.4f}")
        if kp_idx in (5, 6, 11, 12):
            assert kc > 0.5, f"Expected keypoint {name} conf > 0.5, got {kc}"

    empty_out = run_image(EMPTY_IMG)
    empty_max = float(np.max(empty_out[4]))
    empty_det = int(np.sum(empty_out[4] >= 0.35))
    print(f"bananamr-empty.jpg max score: {empty_max:.4f}, det >= 0.35: {empty_det}")
    assert empty_det == 0, f"Expected 0 detections on empty image, got {empty_det}"


if __name__ == "__main__":
    export_model()
    verify_model()
    if OLD_OUTPUT.exists():
        OLD_OUTPUT.unlink()
        print(f"Removed obsolete {OLD_OUTPUT}")
