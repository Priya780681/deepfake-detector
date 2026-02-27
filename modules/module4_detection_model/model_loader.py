# modules/module4_detection_model/model_loader.py
"""
Model Loader Module
Loads and caches trained deepfake detection models
"""

import os
import tensorflow as tf
import numpy as np

# Model cache
_model_cache = {}

# Model paths
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
MODEL_PATHS = {
    'cnn': os.path.join(MODEL_DIR, 'cnn_model.h5'),
    'efficientnet': os.path.join(MODEL_DIR, 'efficientnet_model.h5'),
    'xception': os.path.join(MODEL_DIR, 'xception_model.h5'),
    'mesonet': os.path.join(MODEL_DIR, 'mesonet_model.h5')
}

# Model info
MODEL_INFO = {
    'cnn': {
        'name': 'CNN Classifier',
        'input_size': (224, 224),
        'accuracy': '92-95%',
        'speed': 'Fast'
    },
    'efficientnet': {
        'name': 'EfficientNet B0',
        'input_size': (224, 224),
        'accuracy': '94-97%',
        'speed': 'Medium'
    },
    'xception': {
        'name': 'XceptionNet',
        'input_size': (299, 299),
        'accuracy': '95-98%',
        'speed': 'Slow'
    },
    'mesonet': {
        'name': 'MesoNet',
        'input_size': (256, 256),
        'accuracy': '90-93%',
        'speed': 'Fast'
    }
}

def load_model(model_name='cnn', force_reload=False):
    """
    Load a trained model
    
    Args:
        model_name: Name of model to load ('cnn', 'efficientnet', 'xception', 'mesonet')
        force_reload: If True, reload even if cached
        
    Returns:
        Loaded Keras model or None if not found
    """
    global _model_cache
    
    # Return cached model if available
    if not force_reload and model_name in _model_cache:
        print(f"Using cached model: {model_name}")
        return _model_cache[model_name]
    
    # Check if model exists
    model_path = MODEL_PATHS.get(model_name)
    if not model_path:
        print(f"Unknown model: {model_name}")
        return None
    
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("Please train the model first using training/ scripts")
        return None
    
    try:
        # Load model
        print(f"Loading model: {model_name} from {model_path}")
        model = tf.keras.models.load_model(model_path)
        
        # Cache model
        _model_cache[model_name] = model
        
        print(f"✓ Model loaded successfully: {model_name}")
        return model
        
    except Exception as e:
        print(f"Error loading model {model_name}: {e}")
        return None

def get_available_models():
    """
    Get list of available models
    """
    available = []
    for model_name, model_path in MODEL_PATHS.items():
        if os.path.exists(model_path):
            info = MODEL_INFO.get(model_name, {})
            available.append({
                'name': model_name,
                'display_name': info.get('name', model_name),
                'input_size': info.get('input_size', (224, 224)),
                'accuracy': info.get('accuracy', 'Unknown'),
                'speed': info.get('speed', 'Unknown'),
                'path': model_path
            })
    return available

def get_model_info(model_name):
    """
    Get information about a specific model
    """
    return MODEL_INFO.get(model_name, {
        'name': model_name,
        'input_size': (224, 224),
        'accuracy': 'Unknown',
        'speed': 'Unknown'
    })

def create_dummy_model():
    """
    Create a dummy model for testing when no real model exists
    """
    print("Creating dummy model for testing...")
    
    # Simple CNN for testing
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
        tf.keras.layers.MaxPooling2D(2,2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    # Compile
    model.compile(optimizer='adam', loss='binary_crossentropy')
    
    return model

def unload_model(model_name):
    """
    Remove model from cache
    """
    if model_name in _model_cache:
        del _model_cache[model_name]
        print(f"Unloaded model: {model_name}")