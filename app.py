# app.py
"""
Main Flask Application for Deepfake Detection
Handles routes, uploads, and integrates all modules
"""

import os
import logging
from flask import Flask, render_template, request, jsonify, url_for
from werkzeug.utils import secure_filename

# Import modules
from modules.module1_upload.upload_handler import handle_upload
from modules.module2_preprocessing.image_preprocessor import preprocess_image
from modules.module3_feature_extraction.texture_analyzer import analyze_texture
from modules.module4_detection_model.predictor import predict_deepfake
from modules.module5_result_display.result_formatter import format_result
from modules.module5_result_display.explanation_generator import generate_explanation

# Import utils
from utils.file_utils import cleanup_old_files, get_file_info
from utils.metrics import ModelMetrics

# Configure logging
logging.basicConfig(
    filename='logs/app.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(module)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.config.from_object('config.Config')

# Initialize metrics tracker
metrics_tracker = ModelMetrics('deepfake_detector')

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    """Home page - Upload interface"""
    logger.info("✅ Home page accessed")
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle image upload and analysis"""
    logger.info("📤 File upload request received")
    
    try:
        # Check if file exists in request
        if 'file' not in request.files:
            logger.warning("⚠️ No file in request")
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            logger.warning("⚠️ Empty filename")
            return jsonify({'error': 'No file selected'}), 400
        
        # Module 1: Handle upload
        logger.info(f"📄 Processing file: {file.filename}")
        upload_result = handle_upload(file)
        
        if not upload_result['success']:
            logger.error(f"❌ Upload failed: {upload_result['message']}")
            return render_template('index.html', error=upload_result['message'])
        
        filepath = upload_result['filepath']
        filename = upload_result['filename']
        logger.info(f"✅ File uploaded successfully: {filename}")
        
        # Get file info for display
        file_info = get_file_info(filepath)
        
        # Module 2: Preprocess image
        logger.info("🔧 Starting image preprocessing...")
        processed_image = preprocess_image(
            filepath, 
            target_size=app.config['TARGET_SIZE'],
            use_face_detection=app.config['USE_FACE_DETECTION']
        )
        logger.info("✅ Image preprocessing complete")
        
        # Module 3: Extract features (for explanation)
        logger.info("🔍 Extracting image features...")
        features = analyze_texture(processed_image)
        logger.info("✅ Feature extraction complete")
        
        # Module 4: Make prediction
        logger.info("🧠 Making prediction with AI models...")
        prediction = predict_deepfake(
            processed_image, 
            model_type=app.config['DEFAULT_MODEL'],
            threshold=app.config['CONFIDENCE_THRESHOLD']
        )
        logger.info(f"✅ Prediction complete: {prediction['result']} ({prediction['confidence']:.1f}%)")
        
        # Module 5: Format result and generate explanation
        logger.info("📊 Formatting results...")
        result = format_result(prediction, features)
        explanation = generate_explanation(prediction, features)
        result['explanation'] = explanation
        logger.info("✅ Results formatted")
        
        # Clean up old files periodically
        cleanup_old_files(app.config['UPLOAD_FOLDER'], hours=24)
        
        # Render result page
        return render_template(
            'result.html',
            result=result,
            image=filename,
            confidence=prediction['confidence'],
            verdict=prediction['result'],
            processing_time=f"{prediction.get('processing_time', 0):.2f}",
            model_used=prediction.get('model_used', 'ensemble'),
            file_info=file_info
        )
        
    except Exception as e:
        logger.error(f"❌ Unexpected error: {str(e)}")
        return render_template('index.html', error=f"An error occurred: {str(e)}"), 500

@app.route('/about')
def about():
    """About page"""
    logger.info("✅ About page accessed")
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    logger.info("📡 API prediction request received")
    
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        # Handle upload
        upload_result = handle_upload(file)
        
        if not upload_result['success']:
            return jsonify({'error': upload_result['message']}), 400
        
        filepath = upload_result['filepath']
        
        # Preprocess
        processed_image = preprocess_image(filepath)
        
        # Predict
        prediction = predict_deepfake(processed_image)
        
        # Clean up
        os.remove(filepath)
        
        # Return JSON response
        return jsonify({
            'success': True,
            'result': prediction['result'],
            'confidence': prediction['confidence'],
            'processing_time': prediction.get('processing_time', 0)
        })
        
    except Exception as e:
        logger.error(f"❌ API error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'modules': ['upload', 'preprocessing', 'feature_extraction', 'detection', 'result_display'],
        'model': app.config['DEFAULT_MODEL']
    })

@app.errorhandler(404)
def not_found_error(error):
    """Handle 404 errors"""
    return render_template('index.html', error="Page not found"), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"❌ Internal server error: {error}")
    return render_template('index.html', error="Internal server error"), 500

# Context processor to inject current year into templates
@app.context_processor
def inject_year():
    return {'current_year': datetime.now().year}

if __name__ == '__main__':
    app.run(debug=True)