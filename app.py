from flask import Flask, render_template, request, send_file
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet import preprocess_input
from werkzeug.utils import secure_filename
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from datetime import datetime
import numpy as np
import os
from PIL import Image
import json
import io

# -----------------------------
# Configuration
# -----------------------------
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
REPORT_FOLDER = os.path.join(BASE_DIR, 'static', 'reports')
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'ninetyfiveacc_model.h5')
CLASSES_PATH = os.path.join(BASE_DIR, 'model', 'classes.json')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMAGE_SIZE = (224, 224)

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER

# -----------------------------
# Model Loading
# -----------------------------
print("Loading model...")
model = load_model(MODEL_PATH)
print("Model loaded successfully!")

if os.path.exists(CLASSES_PATH):
    with open(CLASSES_PATH, 'r') as f:
        classes = json.load(f)
else:
    classes = ['Glioma', 'Meningioma', 'No Tumor', 'Pituitary']

# Ensure folders exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# -----------------------------
# Helper Functions
# -----------------------------
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize(IMAGE_SIZE)
    arr = np.array(img).astype('float32')
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr

def generate_pdf_report(tumor_type, confidence, severity, location, filename):
    """Generate report dynamically in memory for download"""
    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=letter)
    pdf.setTitle("Brain Tumor Detection Report")

    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(180, 750, "Brain Tumor Detection Report")

    pdf.setFont("Helvetica", 12)
    pdf.drawString(50, 710, f"Generated on: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}")
    pdf.drawString(50, 690, f"Image File: {filename}")
    pdf.drawString(50, 670, f"Tumor Type: {tumor_type}")
    pdf.drawString(50, 650, f"Confidence: {confidence}%")
    pdf.drawString(50, 630, f"Severity: {severity}")
    pdf.drawString(50, 610, f"Likely Location: {location}")

    pdf.setFont("Helvetica-Oblique", 10)
    pdf.drawString(50, 580, "Note: This is an AI-based prediction. Always consult a doctor for confirmation.")

    pdf.showPage()
    pdf.save()
    buffer.seek(0)
    return buffer

# -----------------------------
# Routes
# -----------------------------
@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' not in request.files:
            return render_template('index.html', error='No file part')

        file = request.files['file']
        if file.filename == '':
            return render_template('index.html', error='No selected file')

        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)

            x = preprocess_image(filepath)
            preds = model.predict(x)[0]
            top_idx = int(np.argmax(preds))
            confidence = round(float(preds[top_idx]) * 100, 2)
            label = classes[top_idx] if isinstance(classes, list) else list(classes.values())[top_idx]

            severity = "High" if confidence > 85 else "Moderate" if confidence > 60 else "Low"
            location = "Frontal Lobe"  # placeholder

            return render_template('result.html',
                                   filename=filename,
                                   tumor_type=label,
                                   confidence=confidence,
                                   severity=severity,
                                   location=location)
        else:
            return render_template('index.html', error='Invalid file type')

    return render_template('index.html')


@app.route('/download_report', methods=['POST'])
def download_report():
    tumor_type = request.form['tumor_type']
    confidence = request.form['confidence']
    severity = request.form['severity']
    location = request.form['location']
    filename = request.form['filename']

    pdf_buffer = generate_pdf_report(tumor_type, confidence, severity, location, filename)

    return send_file(pdf_buffer,
                     as_attachment=True,
                     download_name=f"{tumor_type}_report.pdf",
                     mimetype='application/pdf')

# -----------------------------
# Run
# -----------------------------
if __name__ == '__main__':
    app.run(debug=True)
