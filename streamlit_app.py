
import streamlit as st
import requests
from PIL import Image
from io import BytesIO
import os
import base64

# API Configuration
API_URL = os.getenv(
    "API_URL",
    "http://backend:8000/predict"
)

# Page Configuration
st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="centered"
)

# Application Title
st.title("🌱 AgriVision-AI")
st.subheader("Tomato Plant Disease Detection")

st.write(
    "Upload a tomato leaf image to detect possible diseases."
)

st.divider()

# Image Upload
uploaded_file = st.file_uploader(
    "Choose a Tomato Leaf Image",
    type=["jpg", "jpeg", "png"]
)

# Display Image Immediately After Upload
if uploaded_file is not None:

    image_bytes = uploaded_file.getvalue()

    try:
        # Validate and load image
        image = Image.open(BytesIO(image_bytes))
        image.load()

        st.success("Image uploaded successfully!")

        st.subheader("📷 Uploaded Image")

        # Convert image to Base64
        encoded_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        # Display image directly in browser
        st.markdown(
            f"""
            <div style="text-align:center;">
                <img
                    src="data:{uploaded_file.type};base64,{encoded_image}"
                    style="
                        width:100%;
                        max-width:500px;
                        height:auto;
                        border-radius:12px;
                        object-fit:contain;
                    "
                />
            </div>
            """,
            unsafe_allow_html=True
        )

        st.caption(uploaded_file.name)

        st.divider()

        # Prediction Button
        if st.button(
            "🔍 Predict Disease",
            type="primary"
        ):

            with st.spinner("Analyzing image... Please wait"):

                try:
                    response = requests.post(
                        API_URL,
                        files={
                            "file": (
                                uploaded_file.name,
                                image_bytes,
                                uploaded_file.type
                            )
                        },
                        timeout=120
                    )

                    if response.status_code == 200:

                        result = response.json()

                        st.subheader("📊 Prediction Results")

                        if result["is_tomato_leaf"]:

                            st.success(
                                "✅ Tomato Leaf Detected!"
                            )

                            st.metric(
                                "Leaf Validation Confidence",
                                f'{result["validator_confidence"]}%'
                            )

                            st.divider()

                            st.subheader(
                                "🌿 Disease Detection"
                            )

                            st.write(
                                f'**Predicted Disease:** '
                                f'{result["predicted_disease"]}'
                            )

                            st.metric(
                                "Disease Confidence",
                                f'{result["disease_confidence"]}%'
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
                                f'{result["validator_confidence"]}%'
                            )

                    else:

                        st.error(
                            f"API Error: {response.status_code}"
                        )

                        st.write(response.text)

                except requests.exceptions.RequestException as error:

                    st.error(
                        f"API Connection Error: {error}"
                    )

    except Exception as error:

        st.error(f"Invalid Image: {error}")
