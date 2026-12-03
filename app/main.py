
from fastapi import FastAPI, UploadFile, File, HTTPException
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import tempfile
import os
import io

from src.validator import validate_tomato_leaf
from app.predictor import predict_disease

app = FastAPI(
    title="AgriVision-AI API",
    description="Tomato Plant Disease Detection API",
    version="2.0.0"
)

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB


@app.get("/")
def home():
    return {
        "message": "Welcome to AgriVision-AI API",
        "status": "Running"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_types = ["image/jpeg", "image/png"]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG and PNG images are allowed"
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty"
        )

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must be less than 5 MB"
        )

    # Validate actual image contents
    try:
        with Image.open(io.BytesIO(contents)) as image:
            if image.format not in ["JPEG", "PNG"]:
                raise HTTPException(
                    status_code=400,
                    detail="Invalid image format"
                )
            image.verify()

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is not a valid image"
        )

    temp_path = None

    try:
        suffix = ".png" if file.content_type == "image/png" else ".jpg"

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp_file:
            temp_file.write(contents)
            temp_path = temp_file.name

        # Stage 1: Tomato Leaf Validation
        is_tomato, validator_confidence = validate_tomato_leaf(
            temp_path
        )

        if not is_tomato:
            return {
                "filename": file.filename,
                "is_tomato_leaf": False,
                "validator_confidence": round(
                    validator_confidence, 2
                ),
                "message": "Uploaded image is not a tomato leaf",
                "status": "Prediction rejected"
            }

        # Stage 2: Tomato Disease Prediction
        disease, disease_confidence = predict_disease(
            temp_path
        )

        return {
            "filename": file.filename,
            "is_tomato_leaf": True,
            "validator_confidence": round(
                validator_confidence, 2
            ),
            "predicted_disease": disease,
            "disease_confidence": round(
                disease_confidence, 2
            ),
            "status": "Prediction successful"
        }

    except HTTPException:
        raise

    except Exception as e:
        print("Prediction Error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="An error occurred during disease prediction"
        )

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        await file.close()
