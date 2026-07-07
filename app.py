from flask import Flask, render_template, request, jsonify, send_from_directory
from ultralytics import YOLO
import cv2
import numpy as np
import base64
import os
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Lazy model loading
models = {}
def get_model():
    if 'model' not in models:
        print("🔍 Loading YOLO model...")
        models['model'] = YOLO('yolov8n.pt')
        print("✅ Model ready!")
    return models['model']

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    """Image upload detection"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file'}), 400
    
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    img = cv2.imread(filepath)
    model = get_model()
    results = model(img)
    
    result_img = results[0].plot()
    result_path = filepath.replace('.', '_detected.')
    cv2.imwrite(result_path, result_img)
    
    detections = []
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls = model.names[int(box.cls)]
            conf = float(box.conf)
            detections.append({'class': cls, 'confidence': f"{conf:.2f}"})
    
    return jsonify({
        'original': filename,
        'result': os.path.basename(result_path),
        'detections': detections,
        'count': len(detections)
    })

@app.route('/webcam_detect', methods=['POST'])
def webcam_detect():
    """Fixed Live webcam frame detection"""
    try:
        # Get base64 image data from frontend
        data = request.json.get('image')
        if not data:
            return jsonify({'error': 'No image data'}), 400
        
        # Remove data URL prefix if present (data:image/jpeg;base64,)
        if data.startswith('data:image'):
            data = data.split(',')[1]
        
        # Decode base64 to bytes
        image_bytes = base64.b64decode(data)
        nparr = np.frombuffer(image_bytes, np.uint8)
        
        # Decode to OpenCV frame
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return jsonify({'error': 'Invalid frame data'}), 400
        
        # Ensure frame is in correct format (BGR, uint8)
        if len(frame.shape) != 3 or frame.shape[2] != 3:
            return jsonify({'error': 'Invalid frame format'}), 400
        
        model = get_model()
        results = model(frame, verbose=False)  # verbose=False for faster processing
        
        # Get annotated result
        result_img = results[0].plot()
        
        # Encode result back to base64
        _, buffer = cv2.imencode('.jpg', result_img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        result_base64 = base64.b64encode(buffer).decode('utf-8')
        
        # Extract detections
        detections = []
        if results[0].boxes is not None:
            boxes = results[0].boxes
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i])
                cls_name = model.names[cls_id]
                conf = float(boxes.conf[i])
                # Get box coordinates
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                detections.append({
                    'class': cls_name,
                    'confidence': f"{conf:.2f}",
                    'bbox': [int(x1), int(y1), int(x2), int(y2)]
                })
        
        return jsonify({
            'image': f"data:image/jpeg;base64,{result_base64}",
            'detections': detections,
            'count': len(detections)
        })
        
    except Exception as e:
        print(f"Webcam detection error: {str(e)}")
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)