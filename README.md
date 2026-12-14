# 🌱 AgriVision-AI – Tomato Leaf Disease Detection System

[🚀 **Live Demo – Try AgriVision-AI**](https://tomatoleaf-disease-detection-harish.streamlit.app/)

A Deep Learning-based application that detects tomato leaf diseases using CNN and MobileNetV2 Transfer Learning. The project includes tomato leaf validation, disease classification, an interactive Streamlit interface, a FastAPI prediction backend, and Docker-based deployment support.

---

## 🚀 Project Overview

AgriVision-AI is designed to identify tomato leaf diseases from uploaded images using Deep Learning models.

The system follows a two-stage prediction pipeline:

1. **Tomato Leaf Validation:** Checks whether the uploaded image is a tomato leaf.
2. **Disease Classification:** Predicts the disease category using a fine-tuned MobileNetV2 model.

The application displays the predicted disease and its confidence score.

## ✨ Key Features

- Tomato leaf image validation.
- Tomato disease classification using Deep Learning.
- CNN model development.
- MobileNetV2 Transfer Learning.
- Fine-tuning of pretrained models.
- Image upload and prediction.
- Prediction confidence score.
- Interactive Streamlit frontend.
- FastAPI prediction backend.
- REST API testing through Swagger UI.
- Docker and Docker Compose integration.
- Git and GitHub version control.

## 🧠 Models Used

| Model | Purpose |
|---|---|
| CNN | Initial disease classification |
| MobileNetV2 | Transfer Learning |
| Fine-tuned MobileNetV2 | Final disease prediction |
| MobileNetV2 Validator | Tomato leaf validation |

## 🍅 Disease Classes

The disease classification model identifies the following 10 categories:

1. Tomato Bacterial Spot
2. Tomato Early Blight
3. Tomato Healthy
4. Tomato Late Blight
5. Tomato Leaf Mold
6. Tomato Septoria Leaf Spot
7. Tomato Spider Mites
8. Tomato Target Spot
9. Tomato Mosaic Virus
10. Tomato Yellow Leaf Curl Virus

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Models:** CNN, MobileNetV2
- **Data Processing:** NumPy, Pandas, OpenCV
- **Frontend:** Streamlit
- **Backend:** FastAPI
- **Deployment:** Docker, Docker Compose
- **Version Control:** Git, GitHub

## 📂 Project Structure

```text
AgriVision-AI/
│
├── app/
│   ├── main.py
│   ├── predictor.py
│   └── __init__.py
│
├── src/
│   ├── check_model.py
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── model.py
│   ├── predict.py
│   ├── train.py
│   ├── validator.py
│   └── __init__.py
│
├── dataset/
│   ├── raw/
│   ├── binary_dataset/
│   └── validation/
│
├── models/
│   ├── tomato_disease_cnn.keras
│   ├── tomato_disease_mobilenetv2.keras
│   ├── tomato_disease_mobilenetv2_finetuned.keras
│   └── tomato_leaf_validator_mobilenetv2.keras
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_image_Preprocessing.ipynb
│   ├── 03_cnn_model.ipynb
│   ├── 04_mobilenetv2_model.ipynb
│   ├── 05_fine_tuning.ipynb
│   ├── 06_prediction.ipynb
│   └── 07_tomoto_leaf_validation.ipynb
│
├── streamlit_app.py
├── ui_file.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/HarishMayakuntla/AgriVision-AI.git

cd AgriVision-AI
```

### 2. Install Git LFS

If model files are stored using Git LFS:

```bash
git lfs install
git lfs pull
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 5. Run the Streamlit Application

```bash
python -m streamlit run streamlit_app.py
```

Open the application:

http://localhost:8501

## 🐳 Run Using Docker Compose

Make sure Docker Desktop is installed and running.

Build and start containers:

```bash
docker compose up -d --build
```

Access the applications:

| Service | URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| Swagger API Docs | http://localhost:8000/docs |

Stop the containers:

```bash
docker compose down
```

## ☁️ Live Deployment

The Streamlit application is deployed using Streamlit Community Cloud.

**Live Application:**

https://tomatoleaf-disease-detection-harish.streamlit.app/

The deployed Streamlit application directly loads the trained models and performs tomato leaf validation and disease classification.

## 🔄 Application Workflow

### Deployed Streamlit Workflow

```text
      Upload Image
           |
           v
    Streamlit Frontend
           |
           v
  Tomato Leaf Validator
           |
      +----+----+
      |         |
    Valid     Invalid
      |         |
      v         v
 Disease      Reject
Classifier    Image
      |
      v
Predicted Disease
      |
      v
Confidence Score
      |
      v
 Display Result
```

### Local FastAPI Architecture

```text
      Upload Image
           |
           v
    Streamlit Frontend
           |
           v
     FastAPI Backend
           |
           v
  Tomato Leaf Validator
           |
      +----+----+
      |         |
    Valid     Invalid
      |         |
      v         v
 Disease      Reject
Classifier    Image
      |
      v
Predicted Disease
      |
      v
 Display Result
```

## 📊 Sample Prediction

Example output from a successful prediction:

```json
{
  "is_tomato_leaf": true,
  "validator_confidence": 89.27,
  "predicted_disease": "Tomato_Late_blight",
  "disease_confidence": 93.68,
  "status": "Prediction successful"
}
```

**Note:** The confidence scores are illustrative sample values. Model predictions are not a guarantee of disease diagnosis.

## ⚠️ Limitations

- The validator was trained using a limited dataset of tomato, pepper, and potato images.
- It may incorrectly accept unrelated images.
- Model predictions depend on image quality and training data.
- The model may not generalize to every real-world environment.
- The application is intended as a project demonstration, not a replacement for expert agricultural diagnosis.

## 🔮 Future Improvements

- Expand the validation dataset with diverse non-leaf images.
- Improve model generalization and prediction accuracy.
- Add more plant species and disease categories.
- Improve API monitoring and error handling.
- Enhance the user interface.
- Improve cloud deployment and scalability.

## 👨‍💻 Author

**Harish Mayakuntla**

B.Tech – Computer Science and Engineering (2026)

- GitHub: https://github.com/HarishMayakuntla
- LinkedIn: https://www.linkedin.com/in/harish-mayakuntla/

---

⭐ If you find this project useful, consider giving the repository a star!