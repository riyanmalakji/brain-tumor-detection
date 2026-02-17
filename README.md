# Brain Tumor Detection using Deep Learning (U-Net)

## Overview

This project presents an automated brain tumor detection and analysis system developed using deep learning and medical image processing techniques. The system accepts MRI brain scans as input, performs preprocessing, detects tumor regions using a U-Net segmentation model, extracts clinically relevant tumor features, and generates structured reports.

The objective is to support medical professionals by enabling faster, more consistent, and quantitative tumor assessment while reducing manual effort and diagnostic variability.

---

## Objectives

* Preprocess MRI images to ensure standardized and high-quality inputs
* Detect tumor regions using a deep learning segmentation model
* Extract important tumor characteristics including:

  * Volume
  * Maximum diameter
  * Centroid location
  * Sphericity
  * Irregularity index
* Generate structured outputs in JSON and PDF formats
* Evaluate segmentation quality using metrics such as Dice coefficient

---

## System Workflow

1. Upload MRI image
2. Preprocess image (resize, normalization, CLAHE enhancement, noise handling)
3. Perform tumor segmentation using the trained U-Net model
4. Extract quantitative tumor features from the predicted mask
5. Compute a clinical risk score based on tumor properties
6. Generate visualization and downloadable reports

---

## Project Structure

project/
│
├── model/              Saved trained model files
├── static/             CSS, JavaScript, and image assets for the web interface
├── templates/          HTML templates for the Flask application
├── app.py              Main Flask backend application
├── requirements.txt    Python dependencies
└── tumorclassification_efficientnetb.ipynb   Training and experimentation notebook

---

## Technologies Used

### Programming and Frameworks

* Python 3.8 or higher
* Flask for backend web application
* PyTorch for deep learning model development

### Libraries

* NumPy
* OpenCV
* Albumentations
* Matplotlib
* scikit-learn
* Pillow
* TensorFlow (used in experimentation where applicable)
* ReportLab for PDF report generation

---

## Dataset

The system is trained using publicly available MRI brain tumor datasets such as the LGG dataset, which include MRI scans along with corresponding segmentation masks. These datasets enable supervised learning for tumor localization and feature extraction.

---

## Key Features

* Automated MRI preprocessing pipeline
* Deep learning–based tumor segmentation using U-Net architecture
* Quantitative extraction of tumor measurements
* Clinical risk assessment scoring
* Automated generation of structured JSON and PDF reports
* Simple web interface for uploading MRI scans and viewing results

---

## Results

* Achieved strong segmentation performance with Dice scores approximately in the range of 0.85–0.90 on validation data
* Successfully extracted meaningful tumor features including size, shape, and spatial information
* Generated structured reports containing tumor type, confidence level, severity assessment, and likely location
* Implemented an intuitive three-step workflow: Upload Image, AI Analysis, and Result View

---

## Installation and Setup

### 1. Clone the repository

git clone https://github.com/yourusername/brain-tumor-detection.git
cd brain-tumor-detection

### 2. Install dependencies

pip install -r requirements.txt

### 3. Run the application

python app.py

### 4. Open in browser

http://127.0.0.1:5000/

---

## Future Improvements

* Extend the system to support 3D MRI volumetric analysis
* Improve generalization across multiple tumor datasets
* Deploy as a scalable hospital or clinical web application
* Enable real-time inference on newly uploaded MRI scans
* Enhance risk prediction using additional clinical parameters

---

## Applications

* Medical diagnosis assistance for radiologists
* Accurate tumor segmentation and volume estimation
* Treatment planning support for surgery or radiotherapy
* Longitudinal patient monitoring across multiple scans
* Telemedicine and remote diagnostic workflows
* Research in medical imaging and AI-based tumor analysis

---

## Authors

Adeeb Karbhari
Riyan Malakji

---

## License

This project is intended for academic and research purposes. Additional licensing terms may be added based on repository usage requirements.
