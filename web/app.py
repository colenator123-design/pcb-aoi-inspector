from __future__ import annotations

import json
from pathlib import Path
import subprocess
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "output" / "web"
UPLOAD_ROOT = OUTPUT_ROOT / "uploads"
RESULT_ROOT = OUTPUT_ROOT / "results"
for directory in (UPLOAD_ROOT, RESULT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="PCB AOI Inspector", version="0.1.0")
app.mount("/results", StaticFiles(directory=RESULT_ROOT), name="results")


@app.get("/", response_class=HTMLResponse)
async def home() -> HTMLResponse:
    return HTMLResponse((ROOT / "web" / "index.html").read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/inspect")
async def inspect(
    reference: UploadFile = File(...),
    inspected: UploadFile = File(...),
    threshold: int = 20,
    minimum_area: float = 10.0,
) -> dict:
    if not 0 <= threshold <= 255:
        raise HTTPException(status_code=400, detail="threshold must be in [0, 255]")
    request_id = uuid4().hex
    reference_path = UPLOAD_ROOT / f"{request_id}-reference.jpg"
    inspected_path = UPLOAD_ROOT / f"{request_id}-inspected.jpg"
    result_path = RESULT_ROOT / f"{request_id}.jpg"
    report_path = RESULT_ROOT / f"{request_id}.json"
    reference_path.write_bytes(await reference.read())
    inspected_path.write_bytes(await inspected.read())

    binary = ROOT / "build" / "pcb_aoi"
    if not binary.exists():
        raise HTTPException(status_code=503, detail="C++ binary is not built; run cmake first")
    command = [
        str(binary),
        "--reference", str(reference_path),
        "--inspected", str(inspected_path),
        "--output", str(result_path),
        "--json", str(report_path),
        "--threshold", str(threshold),
        "--min-area", str(minimum_area),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, timeout=90)
    if completed.returncode not in (0, 2):
        raise HTTPException(status_code=422, detail=completed.stderr.strip() or "inspection failed")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["result_image_url"] = f"/results/{result_path.name}"
    return report

