import logging
import traceback
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.models.predict_model import main as predict_main

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Baku timezone
BAKU_TZ = timezone(timedelta(hours=4))

# Initialize FastAPI app
app = FastAPI(
    title="ML Predictor API",
    description="FastAPI backend for ML predictions",
    version="1.0.0",
    docs_url="/docs"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all origins; restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health() -> Dict[str, Any]:
    """Health check endpoint."""
    utc_time = datetime.now(timezone.utc).isoformat()
    baku_time = datetime.now(BAKU_TZ).isoformat()
    return {"status": "healthy", "utc_time": utc_time, "baku_time": baku_time}


@app.post("/predict")
async def predict(file: UploadFile = File(...), target_column: str = None) -> Dict[str, Any]:
    start_time = datetime.now()
    try:
        suffix = Path(file.filename).suffix.lower()
        if suffix not in {".csv", ".xlsx", ".xls"}:
            raise HTTPException(
                status_code=400,
                detail="Invalid file format. Please upload CSV or Excel files only.",
            )

        file_content = await file.read()
        if not file_content:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")

        logger.info(f"Processing file: {file.filename} ({len(file_content)} bytes), target={target_column}")

        # Pass target_column to prediction function
        predictions_result = predict_main(file_content, filename=file.filename, target_column=target_column)

        processing_time = (datetime.now() - start_time).total_seconds()
        return {
            "status": "success",
            "message": "Predictions generated successfully",
            "data": {
                **predictions_result,
                "processing_time_seconds": round(processing_time, 3),
            },
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error during prediction: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(
            status_code=500, detail=f"Internal server error during prediction: {str(e)}"
        )
