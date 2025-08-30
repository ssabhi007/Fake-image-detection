from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
import cv2
import numpy as np
from keras.models import load_model
from PIL import Image
import datetime

app = Flask(__name__)

# Set folder paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "pred")
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

MODEL_PATH = os.path.join(BASE_DIR, "RealFakeImage10Epochs.h5")
model = load_model(MODEL_PATH)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
ALLOWED_EXTENSIONS = {'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route("/", methods=["GET", "POST"])
def index():
    prediction_result = None
    uploaded_filename = None

    if request.method == "POST":
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file and allowed_file(file.filename):
            # Save uploaded file with timestamp to avoid overwriting
            timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
            filename = f"{timestamp}_{file.filename}"
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(save_path)

            # Preprocess image
            image = cv2.imread(save_path)
            if image is None:
                prediction_result = "Error reading image"
            else:
                img = Image.fromarray(image, "RGB")
                img = img.resize((64, 64))
                img = np.array(img)
                input_img = np.expand_dims(img, axis=0) / 255.0

                # Predict
                result = model.predict(input_img)
                predicted_class = np.argmax(result, axis=1)[0]
                prediction_result = "Real" if predicted_class == 0 else "Fake"

            uploaded_filename = filename

    # Show all previously uploaded images
    uploaded_images = sorted(os.listdir(app.config['UPLOAD_FOLDER']), reverse=True)
    uploaded_images = [f for f in uploaded_images if allowed_file(f)]

    return render_template("index.html", result=prediction_result,
                           filename=uploaded_filename, images=uploaded_images)

# Serve uploaded images
@app.route('/pred/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == "__main__":
    app.run(debug=True)
