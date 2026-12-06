"""ONNX Runtime image classifier wrapper for production inference."""

import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


class ONNXImageClassifier:
    """Wrapper around an ONNX Runtime InferenceSession for image classification."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_DIR / "model.onnx",
        classes_path: str | Path = DEFAULT_MODEL_DIR / "classes.json",
        metadata_path: Optional[str | Path] = DEFAULT_MODEL_DIR / "metadata.json",
        intra_op_num_threads: Optional[int] = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.classes_path = Path(classes_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found at: {self.model_path}")
        if not self.classes_path.is_file():
            raise FileNotFoundError(
                f"Class labels file not found at: {self.classes_path}"
            )

        with self.classes_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        self.classes: list[str] = (
            payload["classes"] if isinstance(payload, dict) else list(payload)
        )

        self.metadata: dict[str, Any] = {}
        if metadata_path is not None and Path(metadata_path).is_file():
            with Path(metadata_path).open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        sess_options = ort.SessionOptions()
        threads = (
            intra_op_num_threads
            if intra_op_num_threads is not None
            else int(os.environ.get("ORT_INTRA_OP_THREADS", "2"))
        )
        sess_options.intra_op_num_threads = threads

        ort_device = os.environ.get("ORT_DEVICE", "cpu").lower()
        if ort_device == "gpu":
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name

    @property
    def providers(self) -> list[str]:
        """Return active ONNX Runtime execution providers."""
        return self.session.get_providers()

    @staticmethod
    def preprocess(image: Image.Image) -> np.ndarray:
        """Resize to 224x224 RGB, scale to [0, 1], and convert to NCHW float32."""
        if not isinstance(image, Image.Image):
            raise TypeError("Expected a PIL Image instance.")
        resized = image.convert("RGB").resize(
            (224, 224), resample=Image.Resampling.BILINEAR
        )
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(chw, axis=0)

    def predict(self, image: Image.Image) -> dict[str, Any]:
        """Run ONNX inference on an image and return predicted class and confidence."""
        input_tensor = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: input_tensor})
        logits = outputs[0][0]

        shifted = logits - np.max(logits)
        probs = np.exp(shifted) / np.sum(np.exp(shifted))
        idx = int(np.argmax(probs))
        return {
            "class": self.classes[idx],
            "confidence": round(float(probs[idx]), 4),
        }
