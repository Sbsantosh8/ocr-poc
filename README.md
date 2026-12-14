# eDukaan OCR – three approaches (shared `.venv`, key in `.env` as `Open_ai_key`)

| Folder | Approach | Port |
|---|---|---|
| 1_gpt5_nano | GPT-5 nano, reasoning_effort=low | 8001 |
| 2_florence2 | Florence-2-base (local, CPU ok) | 8002 |
| 3_ocr_library | RapidOCR + layout heuristics | 8003 |

```
.venv\Scripts\activate
cd 1_gpt5_nano ; pip install -r requirements.txt ; uvicorn main:app --port 8001
curl -F file=@sample.png localhost:8001/extract
```
