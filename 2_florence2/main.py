"""Approach 2: Florence-2-base (0.23B, runs on CPU) with <OCR_WITH_REGION> + layout heuristics.
Run: uvicorn main:app --port 8002"""
import io
import os
import re

import torch
from fastapi import FastAPI, File, UploadFile
from PIL import Image, ImageOps
from transformers import AutoProcessor, Florence2ForConditionalGeneration

MODEL_ID = os.getenv("FLORENCE_MODEL", "florence-community/Florence-2-base")
MIN_PART_DIGITS = 8

app = FastAPI(title="OCR - Florence-2 base")
_state = {}


def _load():
    if not _state:
        _state["proc"] = AutoProcessor.from_pretrained(MODEL_ID)
        _state["model"] = Florence2ForConditionalGeneration.from_pretrained(MODEL_ID).eval()
    return _state


def _digits(tok):
    return re.sub(r"[^0-9]", "", tok.replace("O", "0").replace("l", "1").replace("I", "1"))


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    st = _load()
    proc, model = st["proc"], st["model"]
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(await file.read()))).convert("RGB")
    inputs = proc(text="<OCR_WITH_REGION>", images=img, return_tensors="pt")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=1024, num_beams=3)
    raw = proc.batch_decode(ids, skip_special_tokens=False)[0]
    out = proc.post_process_generation(raw, task="<OCR_WITH_REGION>", image_size=img.size)["<OCR_WITH_REGION>"]

    width = img.width
    rows, quantities = [], []
    for quad, label in zip(out["quad_boxes"], out["labels"]):
        xs, ys = quad[0::2], quad[1::2]
        x0, cy, h = min(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys)
        toks = [_digits(t) for t in label.replace("</s>", "").split()]
        toks = [t for t in toks if t]
        parts = [t for t in toks if len(t) >= MIN_PART_DIGITS]
        shorts = [t for t in toks if len(t) <= 3]
        if parts:
            row = {"cy": cy, "h": h, "part_number": parts[-1], "quantity": None}
            if shorts and toks[-1] == shorts[-1] and len(toks) > 1:  # qty on the same line
                row["quantity"] = int(shorts[-1])
            rows.append(row)
        elif shorts and x0 > width * 0.6:
            quantities.append((cy, int(shorts[-1])))

    for cy, q in quantities:
        if rows:
            r = min(rows, key=lambda r: abs(r["cy"] - cy))
            if abs(r["cy"] - cy) <= max(r["h"], 60) * 1.5 and r["quantity"] is None:
                r["quantity"] = q
    return {"items": [{"part_number": r["part_number"], "quantity": r["quantity"]} for r in rows]}
