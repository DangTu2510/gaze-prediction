from flask import Flask, render_template, request
import cv2
import numpy as np
import torch
import torch.nn as nn
import base64
import mediapipe as mp
from io import BytesIO

app = Flask(__name__)

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5
)

# Define the CNN model architecture
class SimpleGazeCNN(nn.Module):
    def __init__(self):
        super(SimpleGazeCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 112x112
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 56x56
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), # 28x28
            nn.Conv2d(128, 256, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),# 14x14
            nn.Conv2d(256, 512, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((1,1))
        )
        self.regressor = nn.Linear(512, 3)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.regressor(x)
        x = x / x.norm(dim=1, keepdim=True)  # unit vector
        return x

# Load the pre-trained model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SimpleGazeCNN().to(device)
model.load_state_dict(torch.load("gaze_cnn.pth", map_location=device))
model.eval()

# Function to predict gaze from an eye image
def predict_gaze_from_eye(eye_img):
    # Prepare input for model
    img_in = cv2.resize(eye_img, (224, 224)).astype(np.float32)/255.0
    img_in = torch.from_numpy(img_in).permute(2, 0, 1).unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        gaze_pred = model(img_in).cpu().numpy()[0]
    
    return gaze_pred

# Function to process image and predict gaze with eye detection
def process_image_with_gaze(img_bytes, scale=80):
    # Convert bytes to numpy array
    nparr = np.frombuffer(img_bytes, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img_bgr is None:
        return None, "❌ Không thể đọc hình ảnh"
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = img_rgb.shape

    results = face_mesh.process(img_rgb)
    if not results.multi_face_landmarks:
        return None, "❌ Không phát hiện khuôn mặt"

    face_landmarks = results.multi_face_landmarks[0]

    # Landmark indices for left/right eyes (Mediapipe FaceMesh)
    LEFT_EYE = [33, 133, 160, 159, 158, 144, 153, 154, 155]
    RIGHT_EYE = [362, 263, 387, 386, 385, 373, 380, 381, 382]

    def get_bbox(landmarks, indices):
        xs = [landmarks.landmark[i].x * w for i in indices]
        ys = [landmarks.landmark[i].y * h for i in indices]
        x_min, x_max = int(min(xs)), int(max(xs))
        y_min, y_max = int(min(ys)), int(max(ys))
        margin = 10
        x_min = max(0, x_min - margin)
        y_min = max(0, y_min - margin)
        x_max = min(w, x_max + margin)
        y_max = min(h, y_max + margin)
        return x_min, y_min, x_max, y_max

    # Crop eyes and predict gaze
    eyes = {"left": LEFT_EYE, "right": RIGHT_EYE}
    preds = {}

    for side, indices in eyes.items():
        x1, y1, x2, y2 = get_bbox(face_landmarks, indices)
        eye_crop = img_rgb[y1:y2, x1:x2]

        if eye_crop.size == 0:
            continue

        # Predict gaze directly from the eye crop
        gaze_pred = predict_gaze_from_eye(eye_crop)
        preds[side] = (gaze_pred, (x1, y1, x2, y2))

        # Draw eye bounding box
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # Draw gaze vector from center of the box
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        end_pred = (int(cx + gaze_pred[0] * scale),
                    int(cy - gaze_pred[1] * scale))
        cv2.arrowedLine(img_rgb, (cx, cy), end_pred, (255, 0, 0), 2, tipLength=0.2)

    # Convert image to base64 for HTML display
    _, buffer = cv2.imencode('.png', cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    img_str = base64.b64encode(buffer).decode('utf-8')
    
    return preds, img_str

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('index.html', error='No file uploaded')
    
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error='No file selected')
    
    if file:
        try:
            # Read file directly into memory without saving
            img_bytes = file.read()
            
            # Convert uploaded image to base64 for display
            uploaded_img_str = base64.b64encode(img_bytes).decode('utf-8')
            
            # Process the image and predict gaze
            preds, result_img_str = process_image_with_gaze(img_bytes)
            
            if preds is None:
                return render_template('index.html', error=result_img_str)
            
            return render_template('result.html', 
                                 preds=preds, 
                                 uploaded_img_data=uploaded_img_str,
                                 result_img_data=result_img_str)
        except Exception as e:
            return render_template('index.html', error=f'Error processing image: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)