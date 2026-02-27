# modules/module4_detection_model/predictor.py
"""
Prediction Module
Makes predictions using loaded models
"""

import numpy as np
import time
from .model_loader import load_model, get_available_models
from .ensemble import ensemble_predict

def predict_deepfake(image, model_name='ensemble', threshold=0.5):
    """
    Make prediction on a single image
    
    Args:
        image: Preprocessed image (with batch dimension)
        model_name: Model to use ('ensemble', 'cnn', 'efficientnet', 'xception')
        threshold: Confidence threshold for REAL/FAKE decision
        
    Returns:
        dict: {
            'result': 'REAL' or 'FAKE',
            'confidence': float (0-100),
            'raw_score': float (0-1),
            'processing_time': float,
            'model_used': str
        }
    """
    start_time = time.time()
    
    try:
        if model_name == 'ensemble':
            # Use ensemble prediction
            prediction = ensemble_predict(image)
            model_used = 'ensemble'
        else:
            # Load specific model
            model = load_model(model_name)
            if model is None:
                # Fallback to dummy prediction
                return dummy_prediction(image, threshold, start_time)
            
            # Make prediction
            prediction = model.predict(image, verbose=0)[0][0]
            model_used = model_name
        
        # Calculate processing time
        processing_time = time.time() - start_time
        
        # Determine result based on threshold
        if prediction > threshold:
            result = "REAL"
            confidence = float(prediction * 100)
        else:
            result = "FAKE"
            confidence = float((1 - prediction) * 100)
        
        return {
            'success': True,
            'result': result,
            'confidence': confidence,
            'raw_score': float(prediction),
            'threshold': threshold,
            'processing_time': processing_time,
            'model_used': model_used
        }
        
    except Exception as e:
        processing_time = time.time() - start_time
        return {
            'success': False,
            'result': 'ERROR',
            'confidence': 0,
            'error': str(e),
            'processing_time': processing_time,
            'model_used': model_name
        }

def batch_predict(images, model_name='ensemble', threshold=0.5):
    """
    Make predictions on multiple images
    
    Args:
        images: List of preprocessed images
        model_name: Model to use
        threshold: Confidence threshold
        
    Returns:
        list: Predictions for each image
    """
    results = []
    
    for image in images:
        result = predict_deepfake(image, model_name, threshold)
        results.append(result)
    
    return results

def predict_with_confidence(image, model_name='ensemble'):
    """
    Get detailed confidence information
    """
    result = predict_deepfake(image, model_name)
    
    if not result['success']:
        return result
    
    # Add confidence interpretation
    confidence = result['confidence']
    
    if confidence >= 90:
        interpretation = "Very High Confidence"
    elif confidence >= 75:
        interpretation = "High Confidence"
    elif confidence >= 60:
        interpretation = "Moderate Confidence"
    elif confidence >= 51:
        interpretation = "Low Confidence"
    else:
        interpretation = "Very Low Confidence"
    
    result['interpretation'] = interpretation
    
    # Add color coding
    if result['result'] == 'REAL':
        result['color'] = 'green'
    else:
        result['color'] = 'red'
    
    return result

def dummy_prediction(image, threshold, start_time):
    """
    Dummy prediction for testing when no model is available
    """
    # Generate random-ish prediction based on image statistics
    if isinstance(image, np.ndarray):
        # Use image statistics to generate pseudo-random but deterministic result
        img_mean = np.mean(image)
        img_std = np.std(image)
        
        # Create deterministic but varied prediction
        raw_score = (img_mean * 0.5 + img_std * 0.3) % 1.0
    else:
        # Completely random
        raw_score = np.random.random()
    
    processing_time = time.time() - start_time
    
    if raw_score > threshold:
        result = "REAL"
        confidence = float(raw_score * 100)
    else:
        result = "FAKE"
        confidence = float((1 - raw_score) * 100)
    
    return {
        'success': True,
        'result': result,
        'confidence': confidence,
        'raw_score': float(raw_score),
        'threshold': threshold,
        'processing_time': processing_time,
        'model_used': 'dummy',
        'warning': 'Using dummy model - train real model for production'
    }

def get_prediction_explanation(result, features=None):
    """
    Get explanation for prediction
    """
    explanation = []
    
    if result['result'] == 'REAL':
        explanation.append("✅ Image appears to be authentic")
        
        if features:
            if features.get('noise_level', 0) > 0.1:
                explanation.append("• Natural noise pattern detected")
            if features.get('texture_complexity', 0) > 5:
                explanation.append("• Complex natural texture present")
            if features.get('prnu_score', 0) > 0.05:
                explanation.append("• Camera fingerprint detected")
    else:
        explanation.append("❌ Image shows signs of manipulation")
        
        if features:
            if features.get('checkerboard_score', 0) > 0.3:
                explanation.append("• Checkerboard artifacts detected (GAN upscaling)")
            if features.get('noise_level', 1) < 0.05:
                explanation.append("• Unusually low noise (AI smoothing)")
            if features.get('grid_pattern_score', 0) > 0.3:
                explanation.append("• Grid patterns in frequency domain")
            if features.get('edge_artifact_score', 0) > 0.5:
                explanation.append("• Artifacts around edges")
    
    explanation.append(f"• Confidence: {result['confidence']:.1f}%")
    
    return explanation