# modules/module4_detection_model/ensemble.py
"""
Ensemble Module
Combines multiple models for better accuracy
"""

import numpy as np
from .model_loader import load_model, get_available_models

class EnsemblePredictor:
    """
    Ensemble predictor that combines multiple models
    """
    
    def __init__(self, model_names=None, weights=None):
        """
        Initialize ensemble
        
        Args:
            model_names: List of model names to use
            weights: Weights for each model (default: equal)
        """
        available_models = get_available_models()
        available_names = [m['name'] for m in available_models]
        
        if not available_names:
            print("No trained models found. Using dummy ensemble.")
            self.models = []
            self.model_names = []
            self.weights = []
            self.is_dummy = True
            return
        
        # Use all available models if none specified
        if model_names is None:
            model_names = available_names[:3]  # Use first 3
        
        # Filter to available models
        self.model_names = [name for name in model_names if name in available_names]
        
        if not self.model_names:
            print("No valid models specified. Using first available.")
            self.model_names = [available_names[0]]
        
        # Load models
        self.models = []
        for name in self.model_names:
            model = load_model(name)
            if model is not None:
                self.models.append(model)
        
        # Set weights (default: equal)
        if weights is None:
            self.weights = [1.0/len(self.models)] * len(self.models)
        else:
            self.weights = weights
            
        self.is_dummy = False
    
    def predict(self, image):
        """
        Make ensemble prediction
        
        Args:
            image: Preprocessed image
            
        Returns:
            float: Weighted average prediction
        """
        if self.is_dummy or not self.models:
            return dummy_ensemble_predict(image)
        
        predictions = []
        
        for model in self.models:
            pred = model.predict(image, verbose=0)[0][0]
            predictions.append(pred)
        
        # Weighted average
        ensemble_pred = np.average(predictions, weights=self.weights)
        
        return ensemble_pred
    
    def predict_with_details(self, image):
        """
        Get ensemble prediction with individual model results
        """
        if self.is_dummy or not self.models:
            pred = dummy_ensemble_predict(image)
            return {
                'ensemble_prediction': pred,
                'individual_predictions': [],
                'model_names': [],
                'weights': []
            }
        
        predictions = []
        
        for i, model in enumerate(self.models):
            pred = model.predict(image, verbose=0)[0][0]
            predictions.append({
                'model': self.model_names[i],
                'prediction': float(pred),
                'weight': float(self.weights[i]),
                'weighted': float(pred * self.weights[i])
            })
        
        ensemble_pred = np.average([p['prediction'] for p in predictions], 
                                  weights=self.weights)
        
        return {
            'ensemble_prediction': float(ensemble_pred),
            'individual_predictions': predictions,
            'model_names': self.model_names,
            'weights': self.weights.tolist() if isinstance(self.weights, np.ndarray) else self.weights
        }

def ensemble_predict(image, model_names=None):
    """
    Quick ensemble prediction
    
    Args:
        image: Preprocessed image
        model_names: List of models to use
        
    Returns:
        float: Ensemble prediction
    """
    predictor = EnsemblePredictor(model_names)
    return predictor.predict(image)

def dummy_ensemble_predict(image):
    """
    Dummy ensemble prediction for testing
    """
    # Use image statistics
    if isinstance(image, np.ndarray):
        img_mean = np.mean(image)
        img_std = np.std(image)
        # Create deterministic but varied prediction
        pred = (img_mean * 0.6 + img_std * 0.4) % 1.0
    else:
        pred = 0.5
    
    return pred

def get_ensemble_info():
    """
    Get information about ensemble configuration
    """
    available = get_available_models()
    
    return {
        'available_models': available,
        'ensemble_size': len(available),
        'recommended': [m['name'] for m in available[:3]],
        'weights': 'equal weighting' if available else 'none'
    }