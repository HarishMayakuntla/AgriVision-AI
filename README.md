# 🌱 AgriVision-AI – Tomato Leaf Disease Detection System

A Deep Learning-based application that detects tomato leaf diseases using CNN and MobileNetV2 Transfer Learning. The project provides an interactive interface using Streamlit, a prediction API using FastAPI, and containerized deployment using Docker Compose.

## 🚀 Project Overview

AgriVision-AI is designed to identify tomato leaf diseases from uploaded images.

The application follows a two-stage prediction pipeline:

1. **Tomato Leaf Validation:** Checks whether the uploaded image is a tomato leaf.
2. **Disease Classification:** Predicts the disease category using a fine-tuned MobileNetV2 model.

## ✨ Key Features

- Tomato leaf image validation.
- Tomato disease classification using Deep Learning.
- CNN and MobileNetV2 model development.
- Transfer Learning and Fine-Tuning.
- FastAPI prediction backend.
- Streamlit interactive frontend.
- Image upload and prediction results.
- Docker and Docker Compose integration.
- REST API testing through Swagger UI.

## 🧠 Models Used

| Model                  | Purpose                        |
| ---------------------- | ------------------------------ |
| CNN                    | Initial disease classification |
| MobileNetV2            | Transfer learning              |
| Fine-tuned MobileNetV2 | Final disease prediction       |
| MobileNetV2 Validator  | Tomato leaf validation         |

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- CNN
- MobileNetV2
- NumPy
- Pandas
- OpenCV
- FastAPI
- Streamlit
- Docker
- Docker Compose
- Git & GitHub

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

### 3. Run Using Docker Compose

Make sure Docker Desktop is installed and running.

```bash
docker compose up -d --build
```

### 4. Access the Application

**Streamlit Frontend:**

[http://localhost:8501](http://localhost:8501)

**FastAPI Backend:**

[http://localhost:8000](http://localhost:8000)

**Swagger API Documentation:**

[http://localhost:8000/docs](http://localhost:8000/docs)

### 5. Stop the Containers

```bash
docker compose down
```

## 🔄 Application Workflow

```text
       Upload Tomato Leaf Image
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
          +-------+-------+
          |               |
        Valid           Invalid
          |               |
          v               v
   Disease Classifier   Reject Image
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

*Note: Confidence scores represent model predictions and are not a guarantee of disease diagnosis.*

## ⚠️ Limitations

- The validator was trained using a limited dataset of tomato, pepper, and potato images.
- It may incorrectly accept unrelated images.
- Model predictions depend on image quality and training data.
- The system is intended as a project demonstration, not a replacement for expert agricultural diagnosis.

## 🔮 Future Improvements

- Expand the validation dataset with diverse non-leaf images.
- Improve model generalization.
- Add more plant species and disease categories.
- Deploy the application to a cloud platform.
- Improve API monitoring and error handling.

## 👨‍💻 Author

**Harish Mayakuntla**

B.Tech – Computer Science and Engineering (2026)

GitHub: [https://github.com/HarishMayakuntla](https://github.com/HarishMayakuntla)

LinkedIn: [https://www.linkedin.com/in/harish-mayakuntla/](https://www.linkedin.com/in/harish-mayakuntla/)

---

⭐ If you find this project useful, consider giving it a star!
