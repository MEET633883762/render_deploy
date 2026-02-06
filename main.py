import os
from datetime import datetime, timezone
from typing import Dict, Any, Optional, List

import requests
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from transformers import pipeline

# Optional (for Health Connect sync from Supabase)
from supabase import create_client
from dotenv import load_dotenv

load_dotenv()

# -------------------------
# Config (use ENV vars)
# -------------------------
USDA_API_KEY = os.getenv("USDA_API_KEY", "").strip()
USDA_BASE = "https://api.nal.usda.gov/fdc/v1"

HF_FOOD101_MODEL = os.getenv("HF_MODEL_ID", "ashaduzzaman/vit-finetuned-food101").strip()
ZS_MODEL_ID = os.getenv("ZS_MODEL_ID", "openai/clip-vit-base-patch32").strip()
FALLBACK_THRESHOLD = float(os.getenv("FALLBACK_THRESHOLD", "0.45"))

# Supabase (server-side only!)
SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
SUPABASE_MEALS_TABLE = os.getenv("SUPABASE_MEALS_TABLE", "meals").strip()

sb = None
if SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY:
    sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)

# -------------------------
# App
# -------------------------
app = FastAPI(title="NutriVision: Food101 + ZeroShot + USDA + HealthConnect Sync")
ALLOWED_ORIGINS = os.get("Allowed_Origins")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in ALLOWED_ORIGINS],  # add emulator access
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -------------------------
# HF Pipelines (load once)
# -------------------------
food101 = pipeline("image-classification", model=HF_FOOD101_MODEL)
zs = pipeline("zero-shot-image-classification", model=ZS_MODEL_ID)

EXTRA_CANDIDATES = [
    "caesar salad", "garden salad", "greek salad", "caprese salad",
    "bruschetta", "garlic bread", "sandwich", "club sandwich",
    "pasta", "pizza", "burger", "sushi", "tacos", "nachos"
]

# -------------------------
# Helpers
# -------------------------
def clean_label(s: str) -> str:
    return (s or "").replace("_", " ").strip()

def _parse_iso(dt: str) -> datetime:
    # accepts "...Z" or "...+00:00"
    if dt.endswith("Z"):
        dt = dt[:-1] + "+00:00"
    return datetime.fromisoformat(dt)

def _iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")

def predict_with_fallback(img: Image.Image, top_k: int) -> Dict[str, Any]:
    # 1) Food-101 top-k
    preds_101 = food101(img, top_k=top_k)
    for p in preds_101:
        p["label_clean"] = clean_label(p.get("label", ""))
        p["score"] = float(p.get("score", 0.0))

    top1 = preds_101[0] if preds_101 else None
    top1_score = float(top1["score"]) if top1 else 0.0

    # If confident: return Food-101
    if top1 and top1_score >= FALLBACK_THRESHOLD:
        return {
            "method": "food101",
            "predictions": preds_101,
            "chosen": top1["label_clean"],
            "chosen_score": top1_score,
        }

    # 2) Zero-shot rerank using candidates (Food101 top-k + extras)
    candidates: List[str] = []
    seen = set()

    for p in preds_101:
        lbl = p["label_clean"].lower()
        if lbl and lbl not in seen:
            candidates.append(p["label_clean"])
            seen.add(lbl)

    for e in EXTRA_CANDIDATES:
        el = e.lower()
        if el not in seen:
            candidates.append(e)
            seen.add(el)

    zs_out = zs(img, candidate_labels=candidates)
    zs_preds = [{"label": r["label"], "score": float(r["score"])} for r in zs_out[:top_k]]

    chosen = zs_preds[0]["label"] if zs_preds else (top1["label_clean"] if top1 else "")

    return {
        "method": "zeroshot_rerank",
        "predictions": zs_preds,                 # what your UI shows as chips
        "chosen": chosen,
        "chosen_score": zs_preds[0]["score"] if zs_preds else top1_score,
        "predictions_food101": preds_101,        # debug (optional)
        "candidates": candidates,                # debug (optional)
    }

# -------------------------
# USDA helpers
# -------------------------
def usda_food_search(query: str, page_size: int = 5) -> Dict[str, Any]:
    url = f"{USDA_BASE}/foods/search"
    params = {"api_key": USDA_API_KEY}
    payload = {"query": query, "pageSize": page_size, "pageNumber": 1}
    r = requests.post(url, params=params, json=payload, timeout=20)
    r.raise_for_status()
    return r.json()

def usda_food_details(fdc_id: int) -> Dict[str, Any]:
    url = f"{USDA_BASE}/food/{fdc_id}"
    params = {"api_key": USDA_API_KEY}
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()

def extract_key_nutrients(food_details: Dict[str, Any]) -> Dict[str, float]:
    wanted = {
        "Energy": ["Energy", "Energy (Atwater General Factors)"],
        "Protein": ["Protein"],
        "Total lipid (fat)": ["Total lipid (fat)", "Total fat (NLEA)"],
        "Carbohydrate, by difference": ["Carbohydrate, by difference", "Carbohydrate"],
        "Fiber": ["Fiber, total dietary", "Dietary Fiber"],
        "Sugars": ["Sugars, total including NLEA", "Sugars, total"],
        "Sodium": ["Sodium, Na"],
    }

    nutrients = food_details.get("foodNutrients", []) or []
    out: Dict[str, float] = {}

    for n in nutrients:
        name = (n.get("nutrient", {}) or {}).get("name") or n.get("nutrientName")
        amount = n.get("amount")
        if not name or amount is None:
            continue
        for key, aliases in wanted.items():
            if any(name.strip().lower() == a.strip().lower() for a in aliases):
                out[key] = float(amount)

    return out

def scale_per_100g(nutrients_100g: Dict[str, float], grams: float) -> Dict[str, float]:
    factor = grams / 100.0
    return {k: round(v * factor, 2) for k, v in nutrients_100g.items()}

# -------------------------
# API
# -------------------------
@app.get("/health")
def health():
    return {
        "ok": True,
        "food101_model": HF_FOOD101_MODEL,
        "zs_model": ZS_MODEL_ID,
        "fallback_threshold": FALLBACK_THRESHOLD,
        "supabase_enabled": bool(sb),
    }

@app.post("/predict")
def predict(image: UploadFile = File(...), top_k: int = Query(5, ge=1, le=10)):
    img = Image.open(image.file).convert("RGB")
    return predict_with_fallback(img, top_k=top_k)

@app.get("/nutrition")
def nutrition(
    query: str = Query(..., min_length=2),
    grams: float = Query(100.0, gt=0, le=2000),
):
    if not USDA_API_KEY:
        raise HTTPException(status_code=500, detail="USDA_API_KEY missing in environment variables.")

    search = usda_food_search(query=query, page_size=5)
    foods = search.get("foods", []) or []
    if not foods:
        return {"query": query, "matched": None, "nutrients": None, "note": "No USDA match found."}

    best = foods[0]
    fdc_id = best.get("fdcId")
    if not fdc_id:
        return {"query": query, "matched": best, "nutrients": None, "note": "Missing fdcId in result."}

    details = usda_food_details(int(fdc_id))
    nutrients_100g = extract_key_nutrients(details)
    nutrients_scaled = scale_per_100g(nutrients_100g, grams)

    return {
        "query": query,
        "grams": grams,
        "matched": {
            "fdcId": fdc_id,
            "description": best.get("description"),
            "brandName": best.get("brandName"),
            "dataType": best.get("dataType"),
        },
        "nutrients_per_100g": nutrients_100g,
        "nutrients_for_grams": nutrients_scaled,
    }

@app.post("/predict-and-nutrition")
def predict_and_nutrition(
    image: UploadFile = File(...),
    top_k: int = Query(5, ge=1, le=10),
    grams: float = Query(200.0, gt=0, le=2000),
):
    img = Image.open(image.file).convert("RGB")
    pred = predict_with_fallback(img, top_k=top_k)
    chosen = pred.get("chosen", "").strip()

    nut = nutrition(query=chosen, grams=grams)
    return {
        "method": pred.get("method"),
        "predictions": pred.get("predictions"),
        "chosen": chosen,
        "chosen_score": pred.get("chosen_score"),
        "nutrition": nut,
        "predictions_food101": pred.get("predictions_food101"),  # optional debug
    }

# -------------------------
# Health Connect sync endpoint (Android pulls meals)
# Reads from Supabase table "meals"
# -------------------------
@app.get("/api/hc/meals")
def hc_meals(
    user_id: str = Query(..., min_length=10),
    since: Optional[str] = Query(None, description="ISO time, e.g. 2026-02-07T00:00:00Z"),
    limit: int = Query(100, ge=1, le=500),
):
    if not sb:
        raise HTTPException(status_code=500, detail="Supabase is not configured on backend.")

    q = sb.table(SUPABASE_MEALS_TABLE).select(
        "id, title, calories, protein_g, carbs_g, fat_g, created_at"
    ).eq("user_id", user_id).order("created_at", desc=False).limit(limit)

    if since:
        q = q.gte("created_at", _iso_z(_parse_iso(since)))

    res = q.execute()
    rows = res.data or []

    meals_out: List[Dict[str, Any]] = []
    for r in rows:
        meals_out.append({
            "id": str(r.get("id")),
            "timestamp": r.get("created_at"),
            "name": r.get("title") or "Meal",
            "calories_kcal": float(r.get("calories") or 0),
            "protein_g": float(r.get("protein_g") or 0),
            "carbs_g": float(r.get("carbs_g") or 0),
            "fat_g": float(r.get("fat_g") or 0),
        })


    return {"ok": True, "count": len(meals_out), "meals": meals_out}
