# config.py
"""
Configuration Settings for Deepfake Detection System
"""

import os
from datetime import timedelta

class Config:
    """Base configuration"""
    
    # Flask settings
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'dev-key-change-this-in-production'
    DEBUG = True
    TESTING = False
    
    # Upload settings
    UPLOAD_FOLDER = 'static/uploads'
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max upload
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
    
    # Model settings
    MODEL_PATH = 'modules/module4_detection_model/models/'
    DEFAULT_MODEL = 'ensemble'  # 'cnn', 'efficientnet', 'xception', 'ensemble'
    CONFIDENCE_THRESHOLD = 0.5  # Above 0.5 = REAL, below = FAKE
    
    # Image processing settings
    TARGET_SIZE = (224, 224)  # Standard input size for models
    USE_FACE_DETECTION = True  # Whether to detect and crop face
    FACE_DETECTION_CONFIDENCE = 0.8
    
    # Feature extraction settings
    EXTRACT_FEATURES = True  # Whether to extract features for explanation
    USE_LBP = True  # Use Local Binary Pattern
    USE_HARALICK = True  # Use Haralick features
    
    # Cache settings
    CACHE_TYPE = 'simple'
    CACHE_DEFAULT_TIMEOUT = 300
    
    # Rate limiting
    RATELIMIT_ENABLED = True
    RATELIMIT_DEFAULT = "100/hour"
    
    # Session settings
    SESSION_TYPE = 'filesystem'
    SESSION_PERMANENT = False
    PERMANENT_SESSION_LIFETIME = timedelta(hours=1)
    
    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FILE = 'logs/app.log'
    
    # Cleanup settings
    AUTO_CLEANUP = True
    CLEANUP_HOURS = 24  # Delete files older than 24 hours
    
    # Performance settings
    USE_GPU = True  # Use GPU if available
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    TESTING = False
    SECRET_KEY = os.environ.get('SECRET_KEY')  # Must be set in production
    
class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True
    TESTING = False
    
class TestingConfig(Config):
    """Testing configuration"""
    DEBUG = False
    TESTING = True
    UPLOAD_FOLDER = 'test_uploads'
    MAX_CONTENT_LENGTH = 1 * 1024 * 1024  # 1MB for testing