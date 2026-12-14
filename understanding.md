# Understanding the project

Goal: read a photo of a handwritten parts list (part numbers on the left, quantities on the right, no fixed layout, a gap between the columns) and return JSON. Three independent approaches are built so they can be compared on the same image.

## Layout

```
eDukaan OCR AI Usecase/
├── .venv/              one shared Python 3.13 virtual environment
├── .env                holds Open_ai_key (used by folder 1 only)
├── sample.png          the reference image
├── 1_gpt5_nano/        main.py, requirements.txt
├── 2_florence2/        main.py, requirements.txt
├── 3_ocr_library/      main.py, requirements.txt
├── README.md
└── understanding.md
```

Each folder is a standalone FastAPI app with one endpoint, `POST /extract`, which takes an image file upload and returns:

```json
{"items": [{"part_number": "278512345678", "quantity": 2}]}
```

`quantity` is `null` when it could not be read. Interactive docs are at `/docs` on each port.

## What each folder uses

### 1_gpt5_nano — port 8001
- **Model:** OpenAI `gpt-5-nano` through the `openai` SDK (chat completions, `reasoning_effort="low"`). Override the model with `OPENAI_MODEL`.
- **How it works:** the image is sent as base64 with a prompt that says: part numbers are about 12 digits, return one entry per row, ignore headers and stains, and if a number is crossed out return only the corrected number written beside it. The reply is parsed as JSON.
- **Needs:** internet and `Open_ai_key` in `.env`. Costs API money per call.
- **Observed:** fast (about 9 s) but inconsistent. Repeated calls on the same image gave different results, including an empty list.

### 2_florence2 — port 8002
- **Model:** Microsoft Florence-2-base (0.23B parameters), loaded as `florence-community/Florence-2-base` with `Florence2ForConditionalGeneration` from `transformers`. Runs on CPU. Override with `FLORENCE_MODEL`.
- **How it works:** Florence-2 does not follow free-form instructions. The service runs its `<OCR_WITH_REGION>` task to get text plus box positions, then applies layout code (shared in spirit with folder 3):
  - Tokens with 8 or more digits are part numbers; if a line holds two, the last one is taken (a correction sits right of the crossed-out number).
  - Short numbers (3 digits or fewer) in the right-hand 40% of the image are quantities, attached to the nearest part-number row.
- **Needs:** about 1 GB download on first run, no GPU, no API key.
- **Observed:** about 45 s to load, about 26 s per image. Digits are often wrong or dropped.

### 3_ocr_library — port 8003
- **Library:** RapidOCR (`rapidocr-onnxruntime`), a fast ONNX-based OCR engine that runs on CPU.
- **How it works:** same layout logic as folder 2, plus two passes: a normal pass over the whole image with relaxed thresholds, and a looser second pass over the right-hand column only, because small handwritten quantities are easily missed.
- **Needs:** nothing beyond the pip packages. No GPU, no API key.
- **Observed:** about 8 s per image and the most accurate part numbers on the sample. Thin handwritten "1" quantities are still missed and come back as `null`.

## How to run

All commands are PowerShell, from `E:\Code\eDukaan OCR AI Usecase`. The packages are already installed in `.venv`.

```powershell
.\.venv\Scripts\Activate.ps1
```

Start a service (one terminal each):

```powershell
cd 1_gpt5_nano;   uvicorn main:app --port 8001
cd 2_florence2;   uvicorn main:app --port 8002
cd 3_ocr_library; uvicorn main:app --port 8003
```

Run `uvicorn` from inside the folder, because each app is `main:app`.

Send an image (from another terminal in the project root):

```powershell
curl.exe -F "file=@sample.png" http://localhost:8001/extract
curl.exe -F "file=@sample.png" http://localhost:8002/extract
curl.exe -F "file=@sample.png" http://localhost:8003/extract
```

Or open `http://localhost:<port>/docs` and use "Try it out".

To reinstall packages from scratch: `pip install -r requirements.txt` inside each folder, using the activated `.venv`.

## Results on sample.png

Correct answer: 6 rows, with the two crossed-out part numbers replaced by their corrections (`194023456704`, `881203495821`).

| Service | Part numbers right | Quantities right | Time |
|---|---|---|---|
| GPT-5 nano | varies per run | varies per run | about 9 s |
| Florence-2-base | 2 of 6 | 4 of 6 | about 29 s |
| RapidOCR | 6 of 6 | 4 of 6 | about 8 s |

This is one image only, so it shows relative behaviour, not measured accuracy.

## Known limitations
- Thin handwritten "1" quantities are missed by both OCR-based services.
- The layout heuristics assume part numbers have at least 8 digits and quantities have at most 3, and that quantities sit in the right 40% of the image.
- The strike-through rule ("take the last number on the row") relies on the correction being written to the right of the crossed-out number.
- Phi-4-Reasoning-Vision-15B was dropped: it needs about 30 GB of memory and a GPU, which this machine does not have.
