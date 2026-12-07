import io
import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from torchvision import models, transforms


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "brain_tumor_model.pt"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"
TEST_DIR = BASE_DIR / "Testing"
STATIC_DIR = BASE_DIR / "static"

CLASS_INFO: dict[str, dict[str, Any]] = {
    "glioma": {
        "display_name": "Glioma",
        "tumor_detected": True,
        "summary": "A tumor arising from glial cells in the brain or spinal cord. Typically appears as an irregular, infiltrative mass on MRI.",
    },
    "meningioma": {
        "display_name": "Meningioma",
        "tumor_detected": True,
        "summary": "A tumor originating from the meninges (protective membranes surrounding the brain). Often well-circumscribed near the outer brain boundary.",
    },
    "notumor": {
        "display_name": "No Tumor",
        "tumor_detected": False,
        "summary": "No neoplastic mass detected in the MRI slice. Normal anatomical brain structures observed.",
    },
    "pituitary": {
        "display_name": "Pituitary Tumor",
        "tumor_detected": True,
        "summary": "An abnormal growth in the pituitary gland located at the base of the brain near the sella turcica.",
    },
}

state: dict[str, Any] = {
    "model": None,
    "transform": None,
    "classes": [],
    "metrics": {},
    "samples": {},
}


def build_inference_model(num_classes: int) -> nn.Module:
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[0].in_features
    model.classifier = nn.Sequential(
        nn.LayerNorm(in_features),
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )
    return model


def load_artifacts() -> None:
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Trained model not found at {MODEL_PATH}. Run train.py first.")
    if not METRICS_PATH.exists():
        raise RuntimeError(f"Metrics file not found at {METRICS_PATH}. Run train.py first.")

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    img_size = checkpoint["img_size"]
    mean = checkpoint["mean"]
    std = checkpoint["std"]

    model = build_inference_model(len(classes))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    samples: dict[str, Path] = {}
    if TEST_DIR.exists():
        for cls in classes:
            cls_dir = TEST_DIR / cls
            if cls_dir.is_dir():
                files = sorted(
                    p for p in cls_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                )
                if files:
                    samples[cls] = files[0]

    state["model"] = model
    state["transform"] = transform
    state["classes"] = classes
    state["metrics"] = metrics
    state["samples"] = samples


@asynccontextmanager
async def lifespan(_app: Starlette):
    load_artifacts()
    yield


async def index(_request: Request):
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


async def health(_request: Request):
    return JSONResponse({
        "status": "ok",
        "model_loaded": state["model"] is not None,
        "classes": state["classes"],
    })


async def get_metrics(_request: Request):
    return JSONResponse(state["metrics"])


async def list_samples(_request: Request):
    items = []
    for cls, path in state["samples"].items():
        info = CLASS_INFO.get(cls, {"display_name": cls.title()})
        items.append({
            "class": cls,
            "display_name": info["display_name"],
            "filename": path.name,
            "image_url": f"/api/samples/{cls}/image",
        })
    return JSONResponse({"samples": items})


async def get_sample_image(request: Request):
    cls = request.path_params["cls"]
    path = state["samples"].get(cls)
    if path is None or not path.exists():
        return JSONResponse({"detail": "Sample not found"}, status_code=404)
    return FileResponse(path)


async def predict(request: Request):
    if state["model"] is None:
        return JSONResponse({"detail": "Model is not loaded"}, status_code=503)

    form = await request.form()
    upload = form.get("file")
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"detail": "No file uploaded"}, status_code=400)

    raw = await upload.read()
    if not raw:
        return JSONResponse({"detail": "Uploaded file is empty"}, status_code=400)
    if len(raw) > 20 * 1024 * 1024:
        return JSONResponse({"detail": "File exceeds 20 MB limit"}, status_code=413)

    try:
        image = Image.open(io.BytesIO(raw))
        orig_format = image.format or "Unknown"
        width, height = image.size
        rgb_image = image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return JSONResponse(
            {"detail": "Invalid image file. Please upload a valid MRI image (JPG, PNG, WEBP)."},
            status_code=400,
        )

    t0 = time.perf_counter()
    tensor = state["transform"](rgb_image).unsqueeze(0)
    with torch.inference_mode():
        logits = state["model"](tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0).tolist()
    inference_ms = (time.perf_counter() - t0) * 1000.0

    classes = state["classes"]
    prob_entries = []
    for cls_name, prob in zip(classes, probs):
        meta = CLASS_INFO.get(cls_name, {"display_name": cls_name.title(), "tumor_detected": True, "summary": ""})
        prob_entries.append({
            "class": cls_name,
            "display_name": meta["display_name"],
            "probability": round(prob, 6),
            "probability_pct": round(prob * 100.0, 2),
        })

    prob_entries.sort(key=lambda x: x["probability"], reverse=True)
    top = prob_entries[0]
    pred_cls = top["class"]
    pred_meta = CLASS_INFO.get(pred_cls, {"display_name": pred_cls.title(), "tumor_detected": True, "summary": ""})

    metrics = state["metrics"]
    test_acc = float(metrics.get("test_accuracy", 0.0))
    per_class = metrics.get("per_class", {})
    cls_acc = float(per_class.get(pred_cls, {}).get("accuracy", test_acc))

    return JSONResponse({
        "predicted_class": pred_cls,
        "display_name": pred_meta["display_name"],
        "tumor_detected": pred_meta["tumor_detected"],
        "clinical_note": pred_meta["summary"],
        "confidence": top["probability"],
        "confidence_pct": top["probability_pct"],
        "model_test_accuracy": test_acc,
        "model_test_accuracy_pct": round(test_acc * 100.0, 2),
        "class_test_accuracy_pct": round(cls_acc * 100.0, 2),
        "probabilities": prob_entries,
        "inference_ms": round(inference_ms, 1),
        "image_info": {
            "filename": getattr(upload, "filename", None) or "uploaded_mri",
            "width": width,
            "height": height,
            "format": orig_format,
        },
    })


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/metrics", get_metrics, methods=["GET"]),
    Route("/api/samples", list_samples, methods=["GET"]),
    Route("/api/samples/{cls}/image", get_sample_image, methods=["GET"]),
    Route("/api/predict", predict, methods=["POST"]),
    Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
]

app = Starlette(routes=routes, lifespan=lifespan)
