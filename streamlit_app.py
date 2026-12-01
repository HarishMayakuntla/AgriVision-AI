
import streamlit as st
import requests
from PIL import Image
import os

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

st.set_page_config(
    page_title="AgriVision AI",
    page_icon="🌱",
    layout="centered"
)

st.title("🌱 AgriVision-AI")
st.subheader("Tomato Plant Disease Detection")

st.write(
    "Upload a tomato leaf image to detect possible diseases."
)

uploaded_file = st.file_uploader(
    "Upload Tomato Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    st.image(
        image,
        caption="Uploaded Image",
        width="stretch"
    )

    if st.button("Predict Disease"):

        with st.spinner("Analyzing image..."):

            try:
                uploaded_file.seek(0)

                response = requests.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file,
                            uploaded_file.type
                        )
                    },
                    timeout=60
                )

                if response.status_code == 200:

                    result = response.json()

                    if result["is_tomato_leaf"]:

                        st.success("Tomato Leaf Detected!")

                        st.metric(
                            "Leaf Validation Confidence",
                            f'{result["validator_confidence"]}%'
                        )

                        st.subheader("Disease Prediction")

                        st.write(
                            f'**Disease:** {result["predicted_disease"]}'
                        )

                        st.metric(
                            "Disease Confidence",
                            f'{result["disease_confidence"]}%'
                        )

                    else:

                        st.error(
                            "This image is not recognized as a tomato leaf."
                        )

                        st.write(
                            "Validation Confidence:",
                            f'{result["validator_confidence"]}%'
                        )

                else:
                    st.error(response.text)

            except requests.exceptions.RequestException as error:
                st.error(f"API Connection Error: {error}")
