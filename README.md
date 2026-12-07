# 🧠 NeuroScan AI — Brain Tumor Classification

**NeuroScan AI** is an AI-powered educational web application that classifies brain MRI images into four categories: **Glioma, Meningioma, No Tumor, and Pituitary Tumor**.

Built using **PyTorch, Starlette, and JavaScript**, the application combines a deep learning image classification model with a browser-based interface to provide real-time predictions, class probabilities, and model evaluation metrics.

> ⚠️ **Disclaimer:** This project is developed strictly for educational and research demonstration purposes. It is not a medical device and must not be used for clinical diagnosis, treatment, or patient-related medical decisions.

---

## ✨ Features

- **MRI Image Upload:** Upload brain MRI images using drag-and-drop or the file browser.
- **AI-Powered Classification:** Predicts one of four brain MRI categories using a trained PyTorch model.
- **Prediction Probabilities:** Displays the model's probability scores for all four classes.
- **Inference Time:** Shows how long the model takes to process an uploaded image.
- **Model Evaluation:** Displays saved evaluation metrics and a confusion matrix.
- **Sample Images:** Explore example MRI images from the testing dataset.
- **REST API:** Backend endpoints for image prediction, model health, metrics, and sample images.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning model |
| Torchvision | Image preprocessing and pretrained models |
| MobileNetV3-Large | Image classification architecture |
| Starlette | Backend API framework |
| Uvicorn | ASGI server |
| HTML, CSS, JavaScript | Frontend interface |
| Scikit-learn | Model evaluation and performance metrics |
| NumPy & Pillow | Numerical operations and image processing |

## 🧠 Model Architecture

NeuroScan AI uses **MobileNetV3-Large**, a lightweight convolutional neural network architecture with ImageNet-pretrained weights.

The model follows a transfer learning approach:

1. Loads MobileNetV3-Large with pretrained ImageNet weights.
2. Freezes the pretrained feature extraction layers.
3. Replaces the original classification layer with a custom classification head for four brain MRI categories.
4. Trains the classification head using the brain MRI dataset.
5. Evaluates the trained model on a separate testing dataset.

### Image Preprocessing

- Images are resized to **224 × 224 pixels**.
- ImageNet normalization is applied.
- The processed image is passed to the trained model for inference.
- Softmax is used to obtain class probability scores.

### Classification Categories

| Class | Description |
|---|---|
| Glioma | Glioma category |
| Meningioma | Meningioma category |
| No Tumor | No tumor detected by the classifier |
| Pituitary | Pituitary tumor category |

## 📊 Model Performance

The following results are recorded in `model/metrics.json` and represent evaluation on the separate testing dataset.

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **93.25%** |
| Macro F1-Score | **93.08%** |
| Best Validation Accuracy | **98.04%** |
| Total Testing Images | 1,600 |
| Images Per Class | 400 |

### Per-Class Recall

| Class | Recall |
|---|---:|
| Glioma | 77.50% |
| Meningioma | 96.50% |
| No Tumor | 99.75% |
| Pituitary | 99.25% |

**Note:** These metrics reflect performance on a particular dataset and do not establish clinical accuracy or reliability. Validation accuracy and test accuracy represent results on different data splits.

## 📁 Project Structure

```text
NeuroScan-AI/
│
├── app.py                     # Starlette backend application
├── train.py                   # Model training and evaluation
│
├── Training/                  # Training dataset
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
├── Testing/                   # Testing dataset
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
│
├── model/
│   ├── brain_tumor_model.pt   # Trained model weights
│   └── metrics.json           # Evaluation metrics and history
│
└── static/
    ├── index.html             # Frontend structure
    ├── styles.css             # UI styling
    └── app.js                 # Frontend functionality
```

The `Training/` and `Testing/` directories follow the folder structure required by `torchvision.datasets.ImageFolder`. Both directories must contain the same four class folders.

## ⚙️ Installation & Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NeuroScan-AI
```

### 2. Create a Virtual Environment

```powershell
python -m venv .venv
```

### 3. Activate the Virtual Environment

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks environment activation, use the virtual environment's Python executable directly.

### 4. Install Dependencies

```powershell
python -m pip install --upgrade pip

python -m pip install torch torchvision numpy pillow scikit-learn starlette python-multipart uvicorn
```

**Requirements:** Use a Python version supported by the installed PyTorch and torchvision releases.

## 🚀 Running the Application

Ensure that the following files exist:

- `model/brain_tumor_model.pt`
- `model/metrics.json`

Start the application from the project root:

```powershell
python -m uvicorn app:app --reload
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

The `Testing/` directory is optional for image prediction but is required for displaying the example images.

## 🏋️ Training the Model

To train the model from scratch using the provided training dataset:

```powershell
python train.py
```

The training script:

- Loads the MRI dataset using `ImageFolder`.
- Applies image resizing and normalization.
- Creates a stratified validation split from the training dataset.
- Uses MobileNetV3-Large with frozen pretrained feature extraction layers.
- Trains the custom classification head.
- Evaluates the model on the separate testing dataset.

After successful execution, the following files are generated:

| File | Description |
|---|---|
| `model/brain_tumor_model.pt` | Trained model weights and preprocessing metadata |
| `model/metrics.json` | Evaluation metrics and training history |

**Note:** The first training run may require an internet connection to download pretrained ImageNet weights if they are not already cached. Training is configured to run on the CPU.

## 🔌 API Endpoints

The backend exposes the following REST API endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the frontend application |
| GET | `/api/health` | Checks model loading status and available classes |
| GET | `/api/metrics` | Returns saved model evaluation metrics |
| GET | `/api/samples` | Lists available example MRI images |
| GET | `/api/samples/{cls}/image` | Returns an example image for a specified class |
| POST | `/api/predict` | Accepts an MRI image and returns predictions |

### Prediction API

The `/api/predict` endpoint accepts an image through a `multipart/form-data` request.

**Request parameter:**

```text
file: <MRI image>
```

The backend validates uploads and rejects empty files and files exceeding **20 MB**.

## 📚 Dataset

This project uses the **Brain Tumor MRI Dataset by Masoud Nickparvar**.

The dataset contains four categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary Tumor

Before redistributing dataset images, verify the current dataset license and usage terms. If redistribution is not permitted, keep the dataset folders outside the public repository and provide instructions for obtaining the dataset.

## ⚠️ Limitations & Responsible Use

- The model classifies one 2D MRI image at a time.
- It does not process complete 3D MRI scans.
- It does not perform tumor localization or segmentation.
- It does not provide a clinical diagnosis.
- Softmax probabilities represent model outputs and are not necessarily calibrated measures of medical certainty.
- Performance metrics are specific to the dataset used for training and evaluation.

This project is intended to demonstrate the practical application of deep learning, transfer learning, image preprocessing, and API development.

---

## 👨‍💻 Author

**Aditya Macharla**

Computer Science and Engineering Student

Interested in Artificial Intelligence, Machine Learning, and Software Development.

---

⭐ If you find this project interesting, consider giving the repository a star!
