
import streamlit as st
import tensorflow as tf
import numpy as np
from pathlib import Path
from PIL import Image

# Project paths
PROJECT_PATH = Path(__file__).resolve().parent

DISEASE_MODEL_PATH = (
    PROJECT_PATH / "models" /
    "tomato_disease_mobilenetv2_finetuned.keras"
)

VALIDATOR_MODEL_PATH = (
    PROJECT_PATH / "models" /
    "tomato_leaf_validator_mobilenetv2.keras"
)

# Disease class names
CLASS_NAMES = [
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

# Page configuration
st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="centered"
)

# Load both models
@st.cache_resource
def load_models():

    disease_model = tf.keras.models.load_model(
        DISEASE_MODEL_PATH
    )

    validator_model = tf.keras.models.load_model(
        VALIDATOR_MODEL_PATH
    )

    return disease_model, validator_model


# Image preprocessing
def prepare_image(image):

    image = image.convert("RGB")
    image = image.resize((160, 160))

    image_array = np.array(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# Tomato leaf validation
def validate_tomato_leaf(
    image_array,
    validator_model
):

    prediction = validator_model.predict(
        image_array,
        verbose=0
    )

    tomato_probability = float(
        prediction[0][0]
    )

    if tomato_probability >= 0.5:

        return True, tomato_probability * 100

    return False, (1 - tomato_probability) * 100


# Disease prediction
def predict_disease(
    image_array,
    disease_model
):

    processed_image = (
        tf.keras.applications.mobilenet_v2.preprocess_input(
            image_array.copy()
        )
    )

    predictions = disease_model.predict(
        processed_image,
        verbose=0
    )

    predicted_index = int(
        np.argmax(predictions[0])
    )

    disease = CLASS_NAMES[predicted_index]

    confidence = float(
        predictions[0][predicted_index] * 100
    )

    return disease, confidence


# Application UI
st.title("🌱 AgriVision-AI")

st.subheader(
    "Tomato Plant Disease Detection"
)

st.write(
    "Upload a tomato leaf image to detect possible diseases."
)

st.divider()


# Image upload
uploaded_file = st.file_uploader(
    "Choose a Tomato Leaf Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    try:

        image = Image.open(
            uploaded_file
        ).convert("RGB")

        st.success(
            "Image uploaded successfully!"
        )

        st.subheader("📷 Uploaded Image")

        st.image(
            image,
            caption=uploaded_file.name,
            width="stretch"
        )

        st.divider()

        # Prediction button
        if st.button(
            "🔍 Predict Disease",
            type="primary"
        ):

            with st.spinner(
                "Loading models and analyzing image..."
            ):

                try:

                    disease_model, validator_model = (
                        load_models()
                    )

                    image_array = prepare_image(
                        image
                    )

                    # Step 1: Validate tomato leaf
                    is_tomato, validator_confidence = (
                        validate_tomato_leaf(
                            image_array,
                            validator_model
                        )
                    )

                    st.subheader(
                        "📊 Prediction Results"
                    )

                    if is_tomato:

                        st.success(
                            "✅ Tomato Leaf Detected!"
                        )

                        st.metric(
                            "Leaf Validation Confidence",
                            f"{validator_confidence:.2f}%"
                        )

                        st.divider()

                        # Step 2: Predict disease
                        disease, disease_confidence = (
                            predict_disease(
                                image_array,
                                disease_model
                            )
                        )

                        st.subheader(
                            "🌿 Disease Detection"
                        )

                        st.write(
                            f"**Predicted Disease:** {disease}"
                        )

                        st.metric(
                            "Disease Confidence",
                            f"{disease_confidence:.2f}%"
                        )

                        st.success(
                            "Prediction Successful!"
                        )

                    else:

                        st.error(
                            "❌ This image is not recognized "
                            "as a tomato leaf."
                        )

                        st.metric(
                            "Validation Confidence",
                            f"{validator_confidence:.2f}%"
                        )

                except Exception as error:

                    st.error(
                        f"Prediction Error: {error}"
                    )

    except Exception as error:

        st.error(
            f"Invalid Image: {error}"
        )
