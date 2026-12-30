
# 🌿 Plant Disease Detection Using Deep Learning

An AI-powered web application that detects plant leaf diseases from uploaded images using **Deep Learning and Transfer Learning**. The application uses a MobileNetV2-based model to classify plant leaf images and provides prediction confidence, top-3 predictions, and Grad-CAM visualizations to help users understand the model's decision.

## 🚀 Live Demo

**Try the live application:** [LeafCheck – Plant Disease Detection](https://plant-disease-detection-e2vqnyy3dp2bq6cizrjhkh.streamlit.app/)

Upload a plant leaf image or capture one using your camera to explore disease predictions, confidence scores, top-3 results, and Grad-CAM visualizations.

## 🚀 Project Overview

Plant diseases can negatively affect crop quality and agricultural productivity. Early identification can help farmers and other users take timely action.

This project uses a deep learning model trained on plant leaf images to identify diseases across **15 plant disease and healthy-leaf categories**. A Streamlit application provides an easy-to-use interface for image-based predictions.

## ✨ Key Features

- **Image Upload:** Upload a plant leaf image for disease classification.
- **Camera Input:** Capture a leaf image directly through the application.
- **Disease Prediction:** Predict the most likely disease category.
- **Confidence Score:** Display the model's prediction confidence.
- **Top-3 Predictions:** View the three most likely classes.
- **Grad-CAM Visualization:** Visualize image regions that influenced the model's prediction.
- **Uncertain Prediction Handling:** Flag predictions with lower confidence or closely competing classes.
- **Downloadable Report:** Download a text report containing the prediction results.
- **Next-Step Guidance:** Display basic guidance based on the predicted category.

## 🧠 Model and Technology

The project uses **MobileNetV2 Transfer Learning** with ImageNet-pretrained weights.

The pretrained convolutional base is used as a feature extractor, with a custom classification head trained to recognize the target plant categories.

### Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning and model training |
| MobileNetV2 | Transfer learning architecture |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Scikit-learn | Model evaluation |
| Matplotlib | Visualizations and confusion matrix |
| Pillow | Image processing |
| Streamlit | Web application |

## 📊 Dataset

The project uses a subset of the PlantVillage plant disease image dataset.

| Dataset Detail | Value |
|---|---:|
| Total Images | 20,638 |
| Number of Classes | 15 |
| Training Images | 14,446 |
| Validation Images | 3,096 |
| Testing Images | 3,096 |
| Image Input Size | 224 × 224 |

### Data Preprocessing

- Image resizing to 224 × 224 pixels.
- Pixel normalization.
- Data augmentation during model training.
- Stratified train-validation-test splitting.

## 📈 Model Performance

The trained model was evaluated on the held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 90% |
| Weighted Precision | 0.91 |
| Weighted Recall | 0.90 |
| Weighted F1-Score | 0.90 |

Additional evaluation includes:
- Classification report
- Confusion matrix
- Precision, recall and F1-score analysis

*These results represent performance on this project's test split and do not guarantee the same performance on real-world images.*

## 🔍 Explainable AI – Grad-CAM

The application integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize which image regions influenced the model's prediction.

Grad-CAM generates a heatmap over the input leaf image, helping users interpret the model's classification behavior.

It is an interpretability aid, not proof that the predicted disease is correct.

## 🖥️ Application Preview

The Streamlit application supports both image upload and camera input.

[**Launch LeafCheck – Live Application**](https://plant-disease-detection-e2vqnyy3dp2bq6cizrjhkh.streamlit.app/)

## 📁 Project Structure

```text
plant-disease-detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── dataset/
│   └── Plant leaf image categories
│
├── models/
│   ├── best_model.keras
│   ├── plant_disease_model.keras
│   └── class_names.json
│
├── results/
│   ├── confusion_matrix.png
│   └── gradcam_sample.png
│
└── src/
    ├── data_preprocessing.py
    ├── train.py
    ├── evaluate.py
    ├── predict.py
    └── gradcam.py
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/taniyaNegi10/plant-disease-detection.git
cd plant-disease-detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**
```bash
source .venv/bin/activate
```

**Windows**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔬 Training and Evaluation

To preprocess the dataset:

```bash
python src/data_preprocessing.py
```

To train the model:

```bash
python src/train.py
```

To evaluate the trained model:

```bash
python src/evaluate.py
```

To generate a Grad-CAM visualization:

```bash
python src/gradcam.py
```

**Note:** The dataset is not included in this repository. Download and arrange the dataset according to the directory structure expected by the preprocessing script before running the training pipeline. The trained model files are included in the repository for running the application.

## ⚠️ Limitations

- The model supports only the 15 categories included in the training dataset.
- Predictions may be less reliable for images captured under different lighting conditions, backgrounds, or camera qualities.
- Grad-CAM visualizations explain model attention but do not establish a medical or agricultural diagnosis.
- The application is an educational AI project and should not replace expert agricultural advice.

## 🔮 Future Improvements

- Expand the dataset to support more plant species and diseases.
- Improve generalization using diverse real-world leaf images.
- Compare additional architectures such as ResNet50 and EfficientNet.
- Explore model calibration and confidence reliability.
- Add multilingual disease information and more detailed treatment guidance.

## 👩‍💻 Author

**Taniya Negi**

B.Tech – Artificial Intelligence and Data Science

- GitHub: [@taniyaNegi10](https://github.com/taniyaNegi10)
- Project Repository: [Plant Disease Detection](https://github.com/taniyaNegi10/plant-disease-detection)

---

⭐ If you find this project interesting, consider giving the repository a star!
