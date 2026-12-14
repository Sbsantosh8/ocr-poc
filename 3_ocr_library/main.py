"""Approach 3: RapidOCR (ONNX, CPU-fast) + layout heuristics. Run: uvicorn main:app --port 8003"""
import io
import re

import numpy as np
from fastapi import FastAPI, File, UploadFile
from PIL import Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

app = FastAPI(title="OCR - RapidOCR")
ocr = RapidOCR()
MIN_PART_DIGITS = 8  # shorter digit strings are quantities / strike-out fragments


def _box(b):
    xs = [p[0] for p in b]; ys = [p[1] for p in b]
    return min(xs), min(ys), max(xs), max(ys)


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(await file.read()))).convert("RGB")
    result, _ = ocr(np.array(img), text_score=0.2, box_thresh=0.2, unclip_ratio=1.2)
    dets = []
    for b, text, conf in result or []:
        x0, y0, x1, y1 = _box(b)
        dets.append(dict(x0=x0, x1=x1, cy=(y0 + y1) / 2, h=y1 - y0, text=text, conf=float(conf)))
    if not dets:
        return {"items": []}

    width = img.width
    rows, quantities = [], []  # rows: one per detected part number; quantities: short numbers in the right column
    for d in sorted(dets, key=lambda d: d["cy"]):
        parts = []
        for tok in d["text"].split():
            t = re.sub(r"[^0-9]", "", tok.replace("O", "0").replace("l", "1").replace("I", "1"))
            if len(t) >= MIN_PART_DIGITS:
                parts.append(t)
            elif t and len(t) <= 3 and d["x0"] > width * 0.6:
                quantities.append((d["cy"], int(t)))
        if parts:  # a correction is written right of a struck-out number -> take the last
            rows.append({"cy": d["cy"], "h": d["h"], "part_number": parts[-1], "quantity": None})

    # second, looser pass over the quantity column only: small handwritten digits are easily missed
    x0 = int(width * 0.6)
    strip, _ = ocr(np.array(img.crop((x0, 0, width, img.height))), text_score=0.1, box_thresh=0.15, unclip_ratio=1.6)
    for b, text, conf in strip or []:
        t = re.sub(r"[^0-9]", "", text)
        if t and len(t) <= 3:
            _, y0, _, y1 = _box(b)
            quantities.append(((y0 + y1) / 2, int(t)))

    # attach each quantity to the nearest row (within one row-height)
    for cy, q in quantities:
        if rows:
            r = min(rows, key=lambda r: abs(r["cy"] - cy))
            if abs(r["cy"] - cy) <= r["h"] * 1.2:
                r["quantity"] = q
    # quantity None = not detected (e.g. a thin handwritten "1")
    return {"items": [{"part_number": r["part_number"], "quantity": r["quantity"]} for r in rows]}
