"""Local LiteRT inference and asset server for the NobodyHere 3D pose workbench."""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import sys
import threading
import time

from ai_edge_litert.interpreter import Interpreter
import numpy as np
from PIL import Image

WORKBENCH_DIR = Path(__file__).resolve().parent
if str(WORKBENCH_DIR) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_DIR))

from blazepose3d_engine import BlazePose3dEngine
from rtmw3d_engine import Rtmw3dEngine

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "app/src/main/assets/SpatialML/banana"
DEMO_DIR = ROOT / "app/src/debug/assets/demo"
MODEL_PATH = ASSETS_DIR / "model/person_yolov8n_pose_320.tflite"
IMG_SIZE = 320

mimetypes.add_type("model/gltf-binary", ".glb")
mimetypes.add_type("application/json", ".json")
mimetypes.add_type("video/mp4", ".mp4")


class PoseEngine:
    """Thread-safe wrapper around the YOLOv8n-pose LiteRT interpreter."""

    def __init__(self, model_path: Path) -> None:
        self._lock = threading.Lock()
        self._interp = Interpreter(model_path=str(model_path))
        self._interp.allocate_tensors()
        in_details = self._interp.get_input_details()
        out_details = self._interp.get_output_details()
        self._in_index = in_details[0]["index"]
        self._out_index = out_details[0]["index"]
        assert list(in_details[0]["shape"]) == [1, IMG_SIZE, IMG_SIZE, 3], in_details[0]["shape"]
        assert list(out_details[0]["shape"]) == [1, 56, 2100], out_details[0]["shape"]

    def infer(self, image_bytes: bytes) -> tuple[bytes, float]:
        t0 = time.perf_counter()
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            arr = (np.asarray(rgb, dtype=np.float32) / 255.0)[None, ...]
        with self._lock:
            self._interp.set_tensor(self._in_index, arr)
            self._interp.invoke()
            out = self._interp.get_tensor(self._out_index)[0]
        raw_bytes = np.ascontiguousarray(out, dtype="<f4").tobytes()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return raw_bytes, elapsed_ms


def resolve_safe(base_dir: Path, rel_path: str) -> Path | None:
    clean = rel_path.lstrip("/")
    if not clean:
        return None
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / clean).resolve()
    if candidate != base_resolved and candidate.is_relative_to(base_resolved) and candidate.is_file():
        return candidate
    return None


def make_handler(engine2d: PoseEngine, engine3d: Rtmw3dEngine, blaze3d: BlazePose3dEngine):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args) -> None:
            # Suppress noisy per-frame /api/infer* logs while keeping errors visible.
            if args and "/api/infer" in str(args[0]) and "200" in str(args):
                return
            super().log_message(format, *args)

        def _send_bytes(self, status: int, data: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _serve_file(self, path: Path | None) -> None:
            if path is None:
                self._send_bytes(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")
                return
            mime, _ = mimetypes.guess_type(str(path))
            mime = mime or "application/octet-stream"
            data = path.read_bytes()
            total = len(data)
            range_hdr = self.headers.get("Range")
            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr[6:].split(",")[0].strip()
                start_s, end_s = spec.split("-", 1)
                start = int(start_s) if start_s else 0
                end = int(end_s) if end_s else total - 1
                end = min(end, total - 1)
                if 0 <= start <= end < total:
                    chunk = data[start : end + 1]
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", mime)
                    self.send_header("Content-Length", str(len(chunk)))
                    self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(chunk)
                    return
            self._send_bytes(HTTPStatus.OK, data, mime, {"Accept-Ranges": "bytes"})

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._serve_file(WORKBENCH_DIR / "index.html")
            elif path == "/api/status":
                payload = json.dumps({"ok": True, "engines": ["blazepose3d", "rtmw3d", "yolov8n"]}).encode("utf-8")
                self._send_bytes(HTTPStatus.OK, payload, "application/json")
            elif path.startswith("/assets/"):
                self._serve_file(resolve_safe(ASSETS_DIR, path[len("/assets/"):]))
            elif path.startswith("/demo/"):
                self._serve_file(resolve_safe(DEMO_DIR, path[len("/demo/"):]))
            else:
                self._send_bytes(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:
            path, _, query = self.path.partition("?")
            if path not in ("/api/infer", "/api/infer3d", "/api/infer_blaze3d"):
                self._send_bytes(HTTPStatus.NOT_FOUND, b"Not found", "text/plain; charset=utf-8")
                return
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0 or length > 20 * 1024 * 1024:
                self._send_bytes(HTTPStatus.BAD_REQUEST, b"Invalid body length", "text/plain; charset=utf-8")
                return
            body = self.rfile.read(length)
            try:
                if path in ("/api/infer3d", "/api/infer_blaze3d"):
                    result = blaze3d.infer(body) if path == "/api/infer_blaze3d" else engine3d.infer(body)
                    raw_bytes = json.dumps(result).encode("utf-8")
                    self._send_bytes(
                        HTTPStatus.OK,
                        raw_bytes,
                        "application/json",
                        {"X-Infer-Ms": f"{result.get('inferMs', 0.0):.2f}"},
                    )
                    return
                raw_bytes, elapsed_ms = engine2d.infer(body)
                headers = {"X-Infer-Ms": f"{elapsed_ms:.2f}"}
                if "with_z=1" in query:
                    yolo_arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(56, 2100)
                    z_list, z_ms = blaze3d.infer_z_for_yolo(body, yolo_arr)
                    headers["X-Yolo-Ms"] = f"{elapsed_ms:.2f}"
                    headers["X-Blaze-Ms"] = f"{z_ms:.2f}"
                    headers["X-Infer-Ms"] = f"{elapsed_ms + z_ms:.2f}"
                    if z_list is not None:
                        headers["X-Blaze-Z"] = ",".join(f"{v:.4f}" for v in z_list)
            except Exception as exc:  # noqa: BLE001
                self._send_bytes(HTTPStatus.BAD_REQUEST, str(exc).encode("utf-8"), "text/plain; charset=utf-8")
                return
            self._send_bytes(
                HTTPStatus.OK,
                raw_bytes,
                "application/octet-stream",
                headers,
            )

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="NobodyHere desktop 3D pose workbench server")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")))
    args = parser.parse_args()

    engine2d = PoseEngine(MODEL_PATH)
    engine3d = Rtmw3dEngine()
    blaze3d = BlazePose3dEngine()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine2d, engine3d, blaze3d))
    print(f"NobodyHere pose workbench listening on http://127.0.0.1:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
