# modules/module4_detection_model/__init__.py
from .model_loader import load_model, get_available_models
from .predictor import predict_deepfake, batch_predict
from .ensemble import ensemble_predict, EnsemblePredictor

__all__ = [
    'load_model', 'get_available_models',
    'predict_deepfake', 'batch_predict',
    'ensemble_predict', 'EnsemblePredictor'
]