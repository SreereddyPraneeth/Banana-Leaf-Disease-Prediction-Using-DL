from flask import Flask, render_template, request, jsonify
import os
import json
import pickle
import numpy as np
from datetime import datetime
from PIL import Image
import io
import base64
import socket
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

DISEASE_INFO = {
    "Black Sigatoka": {
        "precautions": [
            "Remove and destroy infected leaves to reduce spread.",
            "Avoid overhead irrigation; minimize leaf wetness.",
            "Maintain sanitation and proper spacing for airflow."
        ],
        "pesticides": [
            "Mancozeb (0.25%) – spray every 15–20 days.",
            "Propiconazole (0.1%) – systemic fungicide for early control.",
            "Difenoconazole (0.1%) – rotate modes of action to avoid resistance."
        ]
    },
    "Bract Mosaic Virus": {
        "precautions": [
            "Use certified virus-free suckers for planting.",
            "Control aphid vectors promptly.",
            "Rogue (remove) infected plants immediately."
        ],
        "pesticides": [
            "Imidacloprid (0.3 ml/L) – aphid control.",
            "Thiamethoxam (0.3 g/L) – systemic insecticide for vectors."
        ]
    },
    "Insect Pest": {
        "precautions": [
            "Maintain field hygiene; remove crop residues.",
            "Use pheromone traps; monitor regularly.",
            "Avoid waterlogging and excessive nitrogen."
        ],
        "pesticides": [
            "Chlorpyrifos (2 ml/L) – broad-spectrum insecticide.",
            "Cypermethrin (1 ml/L) – foliar pest control.",
            "Neem oil (3%) – eco-friendly alternative."
        ]
    },
    "Moko Disease": {
        "precautions": [
            "Uproot and destroy infected plants immediately.",
            "Disinfect tools frequently (bleach/formalin).",
            "Improve drainage; prevent water stagnation."
        ],
        "pesticides": [
            "No direct chemical cure.",
            "Copper oxychloride (0.3%) – preventive bacterial suppression.",
            "Apply lime/bleaching powder in infected soil zones."
        ]
    },
    "Panama Disease": {
        "precautions": [
            "Use disease-free planting material.",
            "Avoid movement of contaminated soil/tools.",
            "Practice crop rotation with non-host plants."
        ],
        "pesticides": [
            "Carbendazim (1 g/L) – soil drench.",
            "Trichoderma viride (10 g per plant base) – biocontrol."
        ]
    },
    "Yellow Sigatoka": {
        "precautions": [
            "Prune and destroy infected leaves early.",
            "Maintain spacing for better aeration.",
            "Avoid over-irrigation and excess humidity."
        ],
        "pesticides": [
            "Copper oxychloride (0.25%) – contact fungicide.",
            "Mancozeb (0.3%) – repeat ~15 days depending on severity."
        ]
    },
    "Healthy": {
        "precautions": [
            "Maintain field hygiene and remove plant debris.",
            "Ensure proper spacing and airflow to reduce humidity.",
            "Monitor regularly for early signs of disease or pests."
        ],
        "pesticides": [
            "No treatment required.",
            "Use preventive practices and integrated pest management (IPM)."
        ]
    }
}

_NORMALIZE_LABELS = {
    "Black_Sigatoka": "Black Sigatoka",
    "Bract_Mosaic_Virus": "Bract Mosaic Virus",
    "Insect_Pest": "Insect Pest",
    "Moko_Disease": "Moko Disease",
    "Panama_Disease": "Panama Disease",
    "Yellow_Sigatoka": "Yellow Sigatoka",
    "Healthy": "Healthy"  # keep as-is if needed
}

# Additional alias mapping for variants coming from dataset or models
_ALIAS_LABELS = {
    "panama wilt": "Panama Disease",
    "bract mosaic": "Bract Mosaic Virus",
    "bract mosaic virus": "Bract Mosaic Virus",
    "black sigatoka": "Black Sigatoka",
    "yellow sigatoka": "Yellow Sigatoka",
    "insect pest": "Insect Pest",
    "moko": "Moko Disease",
    "moko disease": "Moko Disease",
    "healthy banana": "Healthy",
}

def _simplify(s: str) -> str:
    import re
    s = s.lower().replace('_', ' ').replace('-', ' ')
    s = re.sub(r"[^a-z\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def _normalize_to_info_key(raw: str) -> str:
    if not isinstance(raw, str):
        return raw
    # First try direct mapping
    mapped = _NORMALIZE_LABELS.get(raw, raw.replace('_', ' '))
    simple = _simplify(mapped)
    # Build lookup from DISEASE_INFO keys
    simple_map = { _simplify(k): k for k in DISEASE_INFO.keys() }
    if simple in simple_map:
        return simple_map[simple]
    # Try aliases
    alias = _ALIAS_LABELS.get(simple)
    if alias:
        return alias
    return mapped

class LightweightPredictor:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.class_names = []
        self.model_loaded = False
        self.is_mock = False
        self.load_model()
    
    def load_model(self):
        """Load the lightweight model"""
        try:
            # Try to load lightweight model first
            if os.path.exists('lightweight_model.pkl'):
                with open('lightweight_model.pkl', 'rb') as f:
                    model_data = pickle.load(f)
                
                self.model = model_data.get('model')
                self.scaler = model_data.get('scaler')
                self.class_names = model_data.get('class_names', [])
                self.is_mock = model_data.get('mock', False)
                self.model_loaded = True
                
                print(f"Lightweight model loaded successfully!")
                print(f"Classes: {self.class_names}")
                print(f"Mock model: {self.is_mock}")
                
            else:
                # Default classes if no model
                self.class_names = [
                    'Black_Sigatoka',
                    'Bract_Mosaic_Virus', 
                    'Healthy',
                    'Insect_Pest',
                    'Moko_Disease',
                    'Panama_Disease',
                    'Yellow_Sigatoka'
                ]
                print("No trained model found. Using default classes.")
                
        except Exception as e:
            print(f"Error loading model: {e}")
            self.class_names = [
                'Black_Sigatoka',
                'Bract_Mosaic_Virus', 
                'Healthy',
                'Insect_Pest',
                'Moko_Disease',
                'Panama_Disease',
                'Yellow_Sigatoka'
            ]
    
    def extract_features(self, image, target_size=(64, 64)):
        """Extract features from image"""
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize image
            img = image.resize(target_size)
            img_array = np.array(img)
            
            # Extract simple statistical features
            features = []
            
            # Color channel means
            features.extend(np.mean(img_array, axis=(0, 1)))
            
            # Color channel standard deviations
            features.extend(np.std(img_array, axis=(0, 1)))
            
            # Flatten a small portion of the image
            small_img = image.resize((8, 8))
            features.extend(np.array(small_img).flatten())
            
            return np.array(features).reshape(1, -1)
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def predict(self, image):
        """Make prediction on image"""
        try:
            # Extract features
            features = self.extract_features(image)
            if features is None:
                return None, "Error extracting features from image"
            
            if self.model_loaded and self.model is not None and not self.is_mock:
                # Real model prediction
                if self.scaler:
                    features = self.scaler.transform(features)
                
                prediction = self.model.predict(features)[0]
                probabilities = self.model.predict_proba(features)[0]
                
                predicted_class = self.class_names[prediction]
                confidence = float(probabilities[prediction])
                
                # Create probability dictionary
                class_probabilities = {}
                for i, class_name in enumerate(self.class_names):
                    class_probabilities[class_name] = float(probabilities[i])
                
            else:
                # Mock prediction
                import random
                predicted_class = random.choice(self.class_names)
                confidence = random.uniform(0.6, 0.95)
                
                # Create mock probabilities
                class_probabilities = {}
                remaining_prob = 1.0 - confidence
                
                for class_name in self.class_names:
                    if class_name == predicted_class:
                        class_probabilities[class_name] = confidence
                    else:
                        class_probabilities[class_name] = remaining_prob / (len(self.class_names) - 1)
            
            result = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_probabilities': class_probabilities
            }
            
            if self.is_mock or not self.model_loaded:
                result['note'] = 'Using mock predictions. Train a model for real results.'
            
            return result, None
            
        except Exception as e:
            return None, f"Error making prediction: {e}"

class CNNPredictor:
    def __init__(self):
        self.model = None
        self.class_names = []
        self.model_loaded = False
        self.model_path = None
        self.load_model()

    def load_model(self):
        try:
            # Prefer best checkpoint if present, else final model
            if os.path.exists('checkpoints/cnn_best.keras'):
                self.model_path = 'checkpoints/cnn_best.keras'
            elif os.path.exists('cnn_model.keras'):
                self.model_path = 'cnn_model.keras'
            else:
                return

            # Load class names from info file if available
            info_path = 'cnn_model_info.json'
            if os.path.exists(info_path):
                with open(info_path, 'r') as f:
                    info = json.load(f)
                    self.class_names = info.get('class_names', [])

            self.model = tf.keras.models.load_model(self.model_path)
            self.model_loaded = True
            print(f"CNN model loaded: {self.model_path}")
            print(f"CNN classes: {self.class_names}")
        except Exception as e:
            print(f"Error loading CNN model: {e}")

    def predict(self, image):
        try:
            if not self.model_loaded or self.model is None:
                return None, "CNN model not loaded"

            # Ensure RGB
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Preprocess for MobileNetV2
            img = image.resize((224, 224))
            arr = np.array(img, dtype=np.float32)
            # Note: The model graph already applies MobileNetV2 preprocess_input.
            # Feed raw pixel values (float32 0..255) and let the model handle preprocessing.
            arr = np.expand_dims(arr, axis=0)

            probs = self.model.predict(arr, verbose=0)[0]

            # If class_names missing, create generic names
            if not self.class_names or len(self.class_names) != len(probs):
                self.class_names = [
                    'Black_Sigatoka',
                    'Bract_Mosaic_Virus',
                    'Healthy',
                    'Insect_Pest',
                    'Moko_Disease',
                    'Panama_Disease',
                    'Yellow_Sigatoka'
                ]

            pred_idx = int(np.argmax(probs))
            predicted_class = self.class_names[pred_idx] if pred_idx < len(self.class_names) else str(pred_idx)
            confidence = float(probs[pred_idx])

            class_probabilities = {}
            for i, name in enumerate(self.class_names):
                class_probabilities[name] = float(probs[i])

            result = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_probabilities': class_probabilities
            }

            return result, None
        except Exception as e:
            return None, f"Error making CNN prediction: {e}"

# Initialize predictor (prefer CNN if available)
predictor = None
try:
    cnn_candidate = CNNPredictor()
    if cnn_candidate.model_loaded:
        predictor = cnn_candidate
        print("Using CNN predictor")
    else:
        predictor = LightweightPredictor()
        print("Using Lightweight predictor")
except Exception as _e:
    print(f"Falling back to Lightweight predictor due to error: {_e}")
    predictor = LightweightPredictor()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle image prediction"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'})
            
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'})
            
        if file:
            # Read image
            image = Image.open(io.BytesIO(file.read()))
            
            # Make prediction
            result, error = predictor.predict(image)
            
            if error:
                return jsonify({'error': error})
                
            # Convert image to base64 for display
            img_buffer = io.BytesIO()
            image.save(img_buffer, format='PNG')
            img_str = base64.b64encode(img_buffer.getvalue()).decode()
            
            result['image'] = img_str
            result['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            # Normalize predicted class label to match DISEASE_INFO keys
            raw_label = result.get('predicted_class')
            label = _normalize_to_info_key(raw_label)

            # Lookup disease info safely
            info = DISEASE_INFO.get(label, {"precautions":["Data not available."], "pesticides":["Data not available."]})
            if info["precautions"][0] == "Data not available.":
                print(f"[WARN] No DISEASE_INFO found for label '{raw_label}' normalized to '{label}'.")

            # Attach to result for JSON clients
            result['label'] = label
            result['precautions'] = info["precautions"]
            result['pesticides'] = info["pesticides"]

            # If the client prefers HTML (e.g., non-AJAX form), render a template; otherwise return JSON
            accept_json = request.accept_mimetypes['application/json'] >= request.accept_mimetypes['text/html']
            if accept_json:
                return jsonify(result)
            else:
                return render_template(
                    'result.html',
                    label=label,
                    confidence=result.get('confidence', 0.0),
                    image=result.get('image'),
                    precautions=info["precautions"],
                    pesticides=info["pesticides"],
                    timestamp=result.get('timestamp'),
                    all_probabilities=result.get('all_probabilities', {})
                )
            
    except Exception as e:
        return jsonify({'error': f'Error processing image: {str(e)}'})

@app.route('/about')
def about():
    """About page"""
    return render_template('about.html')

@app.route('/model_info')
def model_info():
    """Model information page"""
    try:
        if os.path.exists('model_info.json'):
            with open('model_info.json', 'r') as f:
                info = json.load(f)
            return render_template('model_info.html', model_info=info)
        else:
            mock_info = {
                'model_name': 'Banana Leaf Disease Detection',
                'status': 'No trained model found',
                'classes': predictor.class_names,
                'note': 'Run training script to create a model'
            }
            return render_template('model_info.html', model_info=mock_info)
    except Exception as e:
        return render_template('model_info.html', model_info=None, error=str(e))

@app.route('/train')
def train_page():
    """Training page"""
    return """
    <html>
    <head><title>Train Model</title></head>
    <body style="font-family: Arial, sans-serif; margin: 40px;">
        <h1>🍌 Train Banana Leaf Disease Model</h1>
        
        <h2>Available Training Options:</h2>
        
        <div style="background: #f0f8ff; padding: 20px; margin: 20px 0; border-radius: 5px;">
            <h3>1. Lightweight Model (Recommended)</h3>
            <p>Fast training using traditional machine learning:</p>
            <pre style="background: #333; color: #fff; padding: 10px;">python train_lightweight.py</pre>
            <p>✅ Fast training (few minutes)<br>
               ✅ Works without GPU<br>
               ✅ Good for quick testing</p>
        </div>
        
        <div style="background: #f0fff0; padding: 20px; margin: 20px 0; border-radius: 5px;">
            <h3>2. Deep Learning Model</h3>
            <p>Advanced CNN model for better accuracy:</p>
            <pre style="background: #333; color: #fff; padding: 10px;">python simple_train.py</pre>
            <p>⚡ Better accuracy<br>
               ⏱️ Longer training time<br>
               🔧 Requires TensorFlow</p>
        </div>
        
        <h2>Dataset Status:</h2>
        <p>Check your dataset organization:</p>
        <pre style="background: #333; color: #fff; padding: 10px;">python check_dataset.py</pre>
        
        <p><a href="/" style="color: #007bff;">← Back to Home</a></p>
    </body>
    </html>
    """

if __name__ == '__main__':
    print("🍌 BANANA LEAF DISEASE DETECTION")
    print("="*60)
    
    if predictor.model_loaded:
        try:
            if isinstance(predictor, CNNPredictor):
                print("Running with CNN model")
            else:
                if getattr(predictor, 'is_mock', False):
                    print("Running with mock model (for demonstration)")
                else:
                    print("Running with trained lightweight model")
        except Exception:
            print("Running with loaded model")
    else:
        print("No model loaded - using random predictions")
    
    print(f"Available classes: {', '.join(predictor.class_names)}")
    print("="*60)
    env_port = os.environ.get('PORT')
    try:
        port = int(env_port) if env_port else 0
    except Exception:
        port = 0
    
    if port == 0:
        def _find_available_port(start=5001, tries=20):
            p = start
            for _ in range(tries):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        s.bind(('0.0.0.0', p))
                        return p
                    except OSError:
                        p += 1
            return start
        port = _find_available_port(5001)

    print(f"Server starting at http://localhost:{port}")
    
    app.run(debug=True, host='0.0.0.0', port=port)  # Using port 5001 to avoid conflict