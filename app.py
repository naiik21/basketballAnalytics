from flask import Flask, render_template, request, send_from_directory, jsonify
import os
from werkzeug.utils import secure_filename
from main import procesar_video  # define la función con el código que ya tienes
import threading

app = Flask(__name__)

UPLOAD_FOLDER = 'videos/uploads'
RESULT_FOLDER = 'videos/result'

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULT_FOLDER'] = RESULT_FOLDER

processing_status = {"done": False, "filename": ""}


@app.route('/', methods=['GET', 'POST'])
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    video = request.files['video']
    if video:
        filename = secure_filename(video.filename)
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        video.save(upload_path)

        output_filename = filename.rsplit('.', 1)[0] + '_result.mp4'
        output_path = os.path.join(app.config['RESULT_FOLDER'], output_filename)

        processing_status["done"] = False
        processing_status["filename"] = output_filename

        threading.Thread(target=procesar_video, args=(upload_path, output_path)).start()

        return jsonify({"status": "processing"})


@app.route('/progress')
def progress():
    return jsonify(processing_status)


@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(app.config['RESULT_FOLDER'], filename, as_attachment=True)
