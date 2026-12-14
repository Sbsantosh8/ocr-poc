# """Approach 1: GPT-5 nano (low reasoning) -> JSON. Run: uvicorn main:app --port 8001"""
# import base64
# import json
# import os
# from pathlib import Path

# from dotenv import load_dotenv
# from fastapi import FastAPI, File, HTTPException, UploadFile
# from openai import OpenAI

# load_dotenv(Path(__file__).resolve().parent.parent / ".env")
# API_KEY = os.getenv("Open_ai_key") or os.getenv("OPENAI_API_KEY")
# MODEL = os.getenv("OPENAI_MODEL", "gpt-5-nano")

# PROMPT = """You are reading a photo of a handwritten parts list. Part numbers are on the left and quantities on the right; layout is unstructured but columns are separated by clear spacing.
# Rules:
# - Return one entry per row, top to bottom.
# - Part numbers are digit strings, usually 12 digits. Read digit by digit, carefully; never repeat, drop or invent digits.
# - Some part numbers are crossed out with a line through them; a corrected number is then written immediately to the right (smaller writing). NEVER return the crossed-out number; return only the corrected one.
# - Ignore headers ("Part No.", "Qty"), stains, fingerprints and background objects.
# - quantity is an integer.
# Return ONLY JSON: {"items":[{"part_number":"<string>","quantity":<int>}]}"""

# app = FastAPI(title="OCR - GPT-5 nano")
# client = OpenAI(api_key=API_KEY) if API_KEY else None


# @app.post("/extract")
# async def extract(file: UploadFile = File(...)):
#     if client is None:
#         raise HTTPException(500, "Open_ai_key missing in .env")
#     data = await file.read()
#     b64 = base64.b64encode(data).decode()
#     mime = file.content_type or "image/jpeg"
#     resp = client.chat.completions.create(
#         model=MODEL,
#         reasoning_effort="low",
#         messages=[{
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": PROMPT},
#                 {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
#             ],
#         }],
#     )
#     try:
#         raw = resp.choices[0].message.content
#         return json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
#     except ValueError:
#         raise HTTPException(502, "Model returned invalid JSON")


"""Approach 2: GPT-4o-mini vision -> JSON. Run: uvicorn main:app --port 8001"""
import base64
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from openai import OpenAI

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
API_KEY = os.getenv("Open_ai_key") or os.getenv("OPENAI_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# PROMPT = """You are reading a photo of a handwritten parts list. Each row has a part number, a part description, and a quantity; layout is unstructured but columns are separated by clear spacing.
# Rules:
# - Return one entry per row, top to bottom.
# - part_number: digit strings, usually 12 digits. Read digit by digit, carefully; never repeat, drop or invent digits.
# - Some part numbers are crossed out with a line through them; a corrected number is then written immediately to the right (smaller writing). NEVER return the crossed-out number; return only the corrected one.
# - part_name: may be written in English, Hindi, Marathi, Gujarati, Tamil, Telugu, Kannada, Malayalam, Bengali, Punjabi, Odia, or any other Indian language/script, or a mix within the same row. Identify the script, read it, and translate the meaning into English. Preserve English technical terms, abbreviations, numbers, dimensions and model codes exactly as written; do not invent or expand them. part_name must be English, Latin characters only — never return Indian-script characters.
# - quantity is an integer.
# - Ignore headers ("Part No.", "Description", "Qty"), stains, fingerprints, crossed-out/cancelled rows and background objects.
# Return ONLY a JSON object: {"items":[{"part_number":"<string>","part_name":"<English string>","quantity":<int>}]}"""



# PROMPT = """You are reading a photo of a handwritten parts list. Each row has a part number, a part description, and a quantity; layout is unstructured but columns are separated by clear spacing.

# Rules:
# - Return one entry per row, top to bottom.
# - part_number: digit strings, usually 12 digits. Read digit by digit, carefully; never repeat, drop or invent digits.
# - Some part numbers are crossed out with a line through them; a corrected number is then written immediately to the right (smaller writing). NEVER return the crossed-out number; return only the corrected one.
# - part_name: may be written in English, Hindi, Marathi, Gujarati, Tamil, Telugu, Kannada, Malayalam, Bengali, Punjabi, Odia, or any other Indian language/script, or a mix within the same row. Identify the script, read it, and translate the meaning into English. Preserve English technical terms, abbreviations, numbers, dimensions and model codes exactly as written; do not invent or expand them. part_name must be English, Latin characters only — never return Indian-script characters.
# - quantity is an integer.
# - Ignore headers ("Part No.", "Description", "Qty"), stains, fingerprints, crossed-out/cancelled rows and background objects.

# OUTPUT FORMAT:

# Return ONLY a valid JSON object with exactly two root keys: "part_number_list" and "part_name_list".

# Structure:

# {
#   "part_number_list": [
#     {
#       "row_number": 1,
#       "part_number": "000092290600",
#       "quantity": 5
#     }
#   ],
#   "part_name_list": [
#     {
#       "row_number": 1,
#       "part_name": "OIL FILTER",
#       "quantity": 5
#     }
#   ]
# }

# OUTPUT REQUIREMENTS:
# 1. Return all part numbers in part_number_list.
# 2. Return all descriptions in part_name_list.
# 3. Assign sequential row_number values starting from 1, following the original top-to-bottom order.
# 4. The row_number must match between both arrays for the same logical item.
# 5. Both arrays must contain the same number of entries.
# 6. Each part_number_list object must contain exactly: row_number, part_number, quantity.
# 7. Each part_name_list object must contain exactly: row_number, part_name, quantity.
# 8. part_number must be a string or null.
# 9. part_name must be an English string using Latin characters only, or null.
# 10. quantity must be an integer or null.
# 11. Preserve leading zeros in part numbers.
# 12. If a field is unreadable, return null instead of guessing.
# 13. Never include crossed-out part numbers or cancelled rows.
# 14. Do not include uncertain_fields or any additional keys.
# 15. Return valid JSON only. No Markdown fences or explanations.

# If no items are identified, return:

# {
#   "part_number_list": [],
#   "part_name_list": []
# }
# """

# PROMPT = """You are reading a photo of a handwritten parts list.

# Your task is to extract the handwritten data row by row, from top to bottom.

# IMPORTANT: Extract each logical row independently. Do not mix part numbers, descriptions or quantities between different rows.

# RULES:

# 1. ROW-WISE EXTRACTION:
# - Identify every logical item row in the image.
# - Extract the part number and its corresponding quantity together.
# - Extract the part name and its corresponding quantity together.
# - Maintain the original top-to-bottom row order.
# - Assign the same row_number to corresponding entries in both arrays.

# 2. PART NUMBER:
# - Part numbers are usually 12 digits but may have different lengths.
# - Read every digit carefully, from left to right.
# - Preserve leading zeros.
# - Never repeat, drop or invent digits.
# - Some part numbers are crossed out, with a corrected number written immediately to the right in smaller handwriting.
# - Ignore the crossed-out number and extract only the corrected number.
# - If the corrected number is unreadable, return null.

# 3. PART NAME:
# - Descriptions may be written in English, Hindi, Marathi, Gujarati, Tamil, Telugu, Kannada, Malayalam, Bengali, Punjabi, Odia or any other Indian language/script.
# - Identify the script and translate the description into English.
# - Preserve English technical terms, abbreviations, numbers, dimensions and model codes exactly as written.
# - Do not invent or expand technical terms.
# - Return English using Latin characters only.
# - If the description is unreadable, return null.

# 4. QUANTITY:
# - Extract the quantity associated with each individual row.
# - Quantity must be an integer.
# - Do not confuse part-number digits with quantities.
# - Do not assign one row's quantity to another row.
# - If quantity is unreadable, return null.

# 5. DOCUMENT CLEANING:
# - Ignore headers such as Part No., Description and Qty.
# - Ignore stains, fingerprints and background objects.
# - Ignore cancelled rows and crossed-out entries.
# - Extract only genuine sales order items.

# OUTPUT FORMAT:

# Return ONLY valid JSON with exactly two root keys:

# {
#   "part_number_list": [
#     {
#       "row_number": 1,
#       "part_number": "<extracted value or null>",
#       "quantity": "<extracted integer or null>"
#     }
#   ],
#   "part_name_list": [
#     {
#       "row_number": 1,
#       "part_name": "<translated description or null>",
#       "quantity": "<extracted integer or null>"
#     }
#   ]
# }

# EXTRACTION REQUIREMENTS:

# 1. Extract data directly from the uploaded image.
# 2. Do not use predefined part numbers, product names, descriptions or quantities.
# 3. Do not assume any fixed part-number pattern or length.
# 4. Do not infer missing information from previous rows or product knowledge.
# 5. Preserve the original top-to-bottom order.
# 6. Use identical row_number values for corresponding entries.
# 7. Extract each logical item exactly once.
# 8. Both arrays must contain the same number of entries.
# 9. Return null for unreadable fields.
# 10. Quantities must be integers or null, not strings.
# 11. Do not add additional keys.
# 12. Return valid JSON only, without explanations or Markdown.

# If no items are identified, return:

# {
#   "part_number_list": [],
#   "part_name_list": []
# }
# """

# app = FastAPI(title="OCR - GPT-4o-mini")
# client = OpenAI(api_key=API_KEY) if API_KEY else None


# @app.post("/extract")
# async def extract(file: UploadFile = File(...)):
#     if client is None:
#         raise HTTPException(500, "Open_ai_key missing in .env")
#     data = await file.read()
#     b64 = base64.b64encode(data).decode()
#     mime = file.content_type or "image/jpeg"
#     resp = client.chat.completions.create(
#         model=MODEL,
#         temperature=0,
#         response_format={"type": "json_object"},
#         messages=[{
#             "role": "user",
#             "content": [
#                 {"type": "text", "text": PROMPT},
#                 {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}},
#             ],
#         }],
#     )
#     try:
#         return json.loads(resp.choices[0].message.content)
#     except ValueError:
#         raise HTTPException(502, "Model returned invalid JSON")

















# --------




