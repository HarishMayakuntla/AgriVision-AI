
from pathlib import Path
import tensorflow as tf
import numpy as np

# Project root directory
PROJECT_PATH = Path(__file__).resolve().parent.parent

# Trained model path
MODEL_PATH = (
    PROJECT_PATH
    / "models"
    / "tomato_disease_mobilenetv2_finetuned.keras"
)

# Class names in the same alphabetical order used during training
class_names = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_mosaic_virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus"
]


def predict_disease(image_path):

    img = tf.keras.utils.load_img(
        image_path,
        target_size=(160, 160)
    )

    img_array = tf.keras.utils.img_to_array(img)

    img_array = np.expand_dims(img_array, axis=0)

    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        img_array
    )

    predictions = model.predict(img_array, verbose=0)

    predicted_index = np.argmax(predictions[0])

    disease = class_names[predicted_index]

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    return disease, confidence
