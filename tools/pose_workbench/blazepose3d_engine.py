"""RTMDet-nano + MediaPipe BlazePose 3D full (.tflite) engine for NobodyHere workbench."""

from __future__ import annotations

import io
import math
from pathlib import Path
import threading
import time
import urllib.request
import zipfile

from ai_edge_litert.interpreter import Interpreter
import numpy as np
import onnxruntime as ort
from PIL import Image

from rtmw3d_engine import (
    DET_MEAN,
    DET_MODEL_PATH,
    DET_MODEL_URL,
    DET_SCORE_MIN,
    DET_SIZE,
    DET_STD,
    KP_MIN,
    MODELS_DIR,
    _clamp,
    _compute_anchor,
    _is_lower_valid,
    ensure_model,
)

BLAZE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
BLAZE_TASK_PATH = MODELS_DIR / "pose_landmarker_full.task"
BLAZE_TFLITE_PATH = MODELS_DIR / "pose_landmarks_detector.tflite"
BLAZE_SIZE = 256
BLAZE_KP_MIN = 0.72

# MediaPipe 33-landmark indices mapped into COCO 17 body order.
MP_TO_COCO = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def ensure_blazepose_model() -> Path:
    """Download MediaPipe pose_landmarker_full.task and extract pose_landmarks_detector.tflite if missing."""
    if BLAZE_TFLITE_PATH.is_file() and BLAZE_TFLITE_PATH.stat().st_size > 0:
        return BLAZE_TFLITE_PATH
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_model(BLAZE_TASK_PATH, BLAZE_TASK_URL)
    with zipfile.ZipFile(BLAZE_TASK_PATH) as zf:
        zf.extract("pose_landmarks_detector.tflite", MODELS_DIR)
    return BLAZE_TFLITE_PATH


class BlazePose3dEngine:
    """Two-stage RTMDet-nano (person detector) + MediaPipe BlazePose 3D full (LiteRT) engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        det_path = ensure_model(DET_MODEL_PATH, DET_MODEL_URL)
        blaze_path = ensure_blazepose_model()
        self._provider = "CPUExecutionProvider+XNNPACK"
        self._det_sess = ort.InferenceSession(str(det_path), providers=["CPUExecutionProvider"])
        self._det_in = self._det_sess.get_inputs()[0].name

        self._interp = Interpreter(model_path=str(blaze_path))
        self._interp.allocate_tensors()
        in_details = self._interp.get_input_details()
        out_details = {d["name"]: d["index"] for d in self._interp.get_output_details()}
        self._blaze_in = in_details[0]["index"]
        self._out_2d = out_details["Identity"]      # [1, 195] -> 39 x (x, y, z, vis, pres)
        self._out_conf = out_details["Identity_1"]  # [1, 1]
        self._out_3d = out_details["Identity_4"]    # [1, 117] -> 39 x (wx, wy, wz) meters

    def infer_z_for_yolo(
        self,
        image_bytes: bytes,
        yolo_raw: np.ndarray,
    ) -> tuple[list[float] | None, float]:
        """Run only BlazePose 3D on the top YOLOv8n bbox to supply relative Z offsets (+Z toward camera)."""
        anchors = yolo_raw.shape[1]
        best_idx = -1
        best_rank = -1.0
        for i in range(anchors):
            sc = float(yolo_raw[4, i])
            if not math.isfinite(sc) or sc < 0.35:
                continue
            w = float(yolo_raw[2, i]) / 320.0
            h = float(yolo_raw[3, i]) / 320.0
            if not (w > 0.02 and h > 0.04):
                continue
            rank = sc * math.sqrt(w * h)
            if rank > best_rank:
                best_rank = rank
                best_idx = i

        if best_idx < 0:
            return None, 0.0

        with Image.open(io.BytesIO(image_bytes)) as raw:
            img = raw.convert("RGB")
        w0, h0 = img.size
        sx = w0 / 320.0
        sy = h0 / 320.0

        cx = float(yolo_raw[0, best_idx]) * sx
        cy = float(yolo_raw[1, best_idx]) * sy
        bw = max(float(yolo_raw[2, best_idx]) * sx, 24.0)
        bh = max(float(yolo_raw[3, best_idx]) * sy, 32.0)

        l_hip_y = float(yolo_raw[5 + 11 * 3 + 1, best_idx]) * sy
        l_hip_c = float(yolo_raw[5 + 11 * 3 + 2, best_idx])
        r_hip_y = float(yolo_raw[5 + 12 * 3 + 1, best_idx]) * sy
        r_hip_c = float(yolo_raw[5 + 12 * 3 + 2, best_idx])
        hips_in = (l_hip_c > 0.25 and l_hip_y < 0.94 * h0) or (r_hip_c > 0.25 and r_hip_y < 0.94 * h0)

        t_pose0 = time.perf_counter()
        if hips_in:
            side = max(bw, bh) * 1.25
        else:
            # Give BlazePose virtual hip room below half-body crops so Z isn't distorted.
            cy += 0.22 * bh
            side = max(bw, bh * 1.40) * 1.25
        crop_x1 = cx - side * 0.5
        crop_y1 = cy - side * 0.5

        roi = img.transform(
            (BLAZE_SIZE, BLAZE_SIZE),
            Image.AFFINE,
            (side / BLAZE_SIZE, 0.0, crop_x1, 0.0, side / BLAZE_SIZE, crop_y1),
            resample=Image.BILINEAR,
        )
        blaze_inp = (np.asarray(roi, dtype=np.float32) / 255.0)[None, ...]

        with self._lock:
            self._interp.set_tensor(self._blaze_in, blaze_inp)
            self._interp.invoke()
            pose_conf = float(self._interp.get_tensor(self._out_conf).reshape(-1)[0])
            w3d = self._interp.get_tensor(self._out_3d).reshape(39, 3).copy()
        pose_ms = (time.perf_counter() - t_pose0) * 1000.0

        if pose_conf < 0.30:
            return None, pose_ms

        root_z = 0.5 * (float(w3d[23, 2]) + float(w3d[24, 2])) if hips_in else 0.5 * (float(w3d[11, 2]) + float(w3d[12, 2]))
        z_list = [-(float(w3d[mp_idx, 2]) - root_z) for mp_idx in MP_TO_COCO]
        return z_list, pose_ms

    def infer(self, image_bytes: bytes) -> dict:
        t_start = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as raw:
            img = raw.convert("RGB")
        w0, h0 = img.size

        # Stage 1: RTMDet-nano 320x320 letterbox (BGR)
        t_det0 = time.perf_counter()
        det_scale = min(DET_SIZE / w0, DET_SIZE / h0)
        nw, nh = max(1, int(round(w0 * det_scale))), max(1, int(round(h0 * det_scale)))
        letterbox = Image.new("RGB", (DET_SIZE, DET_SIZE), (114, 114, 114))
        letterbox.paste(img.resize((nw, nh), Image.BILINEAR), (0, 0))
        det_bgr = np.asarray(letterbox, dtype=np.float32)[..., ::-1]
        det_inp = np.transpose((det_bgr - DET_MEAN) / DET_STD, (2, 0, 1))[None, ...]

        with self._lock:
            dets, labels = self._det_sess.run(None, {self._det_in: det_inp})
        det_ms = (time.perf_counter() - t_det0) * 1000.0

        best = None
        best_rank = -1.0
        for box, cls_id in zip(dets[0], labels[0]):
            sc = float(box[4])
            if int(cls_id) != 0 or sc < DET_SCORE_MIN or not math.isfinite(sc):
                continue
            bx1 = _clamp(float(box[0]) / det_scale, 0.0, float(w0))
            by1 = _clamp(float(box[1]) / det_scale, 0.0, float(h0))
            bx2 = _clamp(float(box[2]) / det_scale, 0.0, float(w0))
            by2 = _clamp(float(box[3]) / det_scale, 0.0, float(h0))
            area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
            rank = sc * math.sqrt(max(area, 1.0))
            if area > 64.0 and rank > best_rank:
                best_rank = rank
                best = (bx1, by1, bx2, by2, sc)

        if best is None:
            return {
                "detected": False,
                "provider": self._provider,
                "detMs": round(det_ms, 2),
                "poseMs": 0.0,
                "inferMs": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        x1, y1, x2, y2, det_score = best

        # Stage 2: Square 256x256 ROI crop + BlazePose 3D full
        t_pose0 = time.perf_counter()
        bcx, bcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        side = max(x2 - x1, y2 - y1, 24.0) * 1.25
        crop_x1 = bcx - side * 0.5
        crop_y1 = bcy - side * 0.5

        roi = img.transform(
            (BLAZE_SIZE, BLAZE_SIZE),
            Image.AFFINE,
            (side / BLAZE_SIZE, 0.0, crop_x1, 0.0, side / BLAZE_SIZE, crop_y1),
            resample=Image.BILINEAR,
        )
        blaze_inp = (np.asarray(roi, dtype=np.float32) / 255.0)[None, ...]

        with self._lock:
            self._interp.set_tensor(self._blaze_in, blaze_inp)
            self._interp.invoke()
            lm2d = self._interp.get_tensor(self._out_2d).reshape(39, 5).copy()
            pose_conf = float(self._interp.get_tensor(self._out_conf).reshape(-1)[0])
            w3d = self._interp.get_tensor(self._out_3d).reshape(39, 3).copy()
        pose_ms = (time.perf_counter() - t_pose0) * 1000.0

        if pose_conf < 0.30:
            return {
                "detected": False,
                "provider": self._provider,
                "detMs": round(det_ms, 2),
                "poseMs": round(pose_ms, 2),
                "inferMs": round((time.perf_counter() - t_start) * 1000.0, 2),
            }

        sx_512 = 512.0 / w0
        sy_512 = 512.0 / h0
        bbox512 = {
            "x1": x1 * sx_512,
            "y1": y1 * sy_512,
            "x2": x2 * sx_512,
            "y2": y2 * sy_512,
            "score": det_score,
        }

        kp2d: list[dict[str, float]] = []
        raw_z: list[float] = []
        for mp_idx in MP_TO_COCO:
            px_img = crop_x1 + float(lm2d[mp_idx, 0]) * (side / BLAZE_SIZE)
            py_img = crop_y1 + float(lm2d[mp_idx, 1]) * (side / BLAZE_SIZE)
            vis = _sigmoid(float(lm2d[mp_idx, 3]))
            pres = _sigmoid(float(lm2d[mp_idx, 4]))
            kp2d.append({
                "x": px_img * sx_512,
                "y": py_img * sy_512,
                "c": min(vis, pres),
            })
            raw_z.append(float(w3d[mp_idx, 2]))

        anchor, px_per_unit, human_px_per_m, hips_valid, ankles_valid = _compute_anchor(kp2d, bbox512, BLAZE_KP_MIN)

        # Ray-locked X/Y anchored to pelvis/torso center + BlazePose 3D metric Z (+Z toward viewer).
        l_hip, r_hip = kp2d[11], kp2d[12]
        l_hip_ok = _is_lower_valid(l_hip, bbox512, BLAZE_KP_MIN)
        r_hip_ok = _is_lower_valid(r_hip, bbox512, BLAZE_KP_MIN)
        if l_hip_ok and r_hip_ok:
            root_x = 0.5 * (l_hip["x"] + r_hip["x"])
            root_y = 0.5 * (l_hip["y"] + r_hip["y"])
            root_z = 0.5 * (raw_z[11] + raw_z[12])
        elif l_hip_ok or r_hip_ok:
            hi = 11 if l_hip_ok else 12
            root_x, root_y, root_z = kp2d[hi]["x"], kp2d[hi]["y"], raw_z[hi]
        else:
            l_sh, r_sh = kp2d[5], kp2d[6]
            sh_ok = l_sh["c"] > KP_MIN and r_sh["c"] > KP_MIN
            sh_x = 0.5 * (l_sh["x"] + r_sh["x"]) if sh_ok else anchor["cx"]
            sh_y = 0.5 * (l_sh["y"] + r_sh["y"]) if sh_ok else (anchor["cy"] - 0.44 * px_per_unit)
            root_x = sh_x
            root_y = sh_y + 0.56 * human_px_per_m
            root_z = 0.5 * (raw_z[5] + raw_z[6])

        kp3d: list[dict[str, float]] = []
        for idx in range(17):
            kp3d.append({
                "x": (kp2d[idx]["x"] - root_x) / human_px_per_m,
                "y": -(kp2d[idx]["y"] - root_y) / human_px_per_m,
                "z": -(raw_z[idx] - root_z),
                "c": kp2d[idx]["c"],
            })

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "detected": True,
            "score": det_score,
            "poseConf": round(pose_conf, 3),
            "kpMin": BLAZE_KP_MIN,
            "provider": self._provider,
            "detMs": round(det_ms, 2),
            "poseMs": round(pose_ms, 2),
            "inferMs": round(total_ms, 2),
            "pxPerUnit": round(px_per_unit, 2),
            "humanPxPerM": round(human_px_per_m, 2),
            "hipsValid": hips_valid,
            "anklesValid": ankles_valid,
            "bbox": bbox512,
            "anchor": anchor,
            "kp2d": kp2d,
            "kp3d": kp3d,
        }
