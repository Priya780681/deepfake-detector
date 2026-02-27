# training/evaluate.py
"""
Model Evaluation Script
Evaluates trained models on test data
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, confusion_matrix, roc_curve, auc,
                            classification_report)
import seaborn as sns
import os

class ModelEvaluator:
    def __init__(self, model_path, test_dir, img_size=224):
        self.model_path = model_path
        self.test_dir = test_dir
        self.img_size = img_size
        self.model = None
        
    def load_model(self):
        """Load trained model"""
        if os.path.exists(self.model_path):
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"✓ Model loaded from {self.model_path}")
        else:
            print(f"✗ Model not found: {self.model_path}")
            return False
        return True
    
    def load_test_data(self):
        """Load test data"""
        test_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        self.test_generator = test_datagen.flow_from_directory(
            self.test_dir,
            target_size=(self.img_size, self.img_size),
            batch_size=32,
            class_mode='binary',
            shuffle=False
        )
        
        print(f"Found {self.test_generator.samples} test images")
        return self.test_generator
    
    def evaluate(self):
        """Run complete evaluation"""
        if not self.load_model():
            return
        
        # Load test data
        test_generator = self.load_test_data()
        
        # Get predictions
        print("\n📊 Generating predictions...")
        predictions = self.model.predict(test_generator, verbose=1)
        predicted_classes = (predictions > 0.5).astype(int).flatten()
        true_classes = test_generator.classes
        
        # Calculate metrics
        self.calculate_metrics(true_classes, predicted_classes, predictions)
        
        # Plot confusion matrix
        self.plot_confusion_matrix(true_classes, predicted_classes)
        
        # Plot ROC curve
        self.plot_roc_curve(true_classes, predictions)
        
        # Show sample predictions
        self.show_sample_predictions(test_generator, predictions, predicted_classes)
    
    def calculate_metrics(self, y_true, y_pred, y_scores):
        """Calculate all metrics"""
        print("\n" + "="*50)
        print("EVALUATION RESULTS")
        print("="*50)
        
        # Basic metrics
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        
        print(f"\nAccuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
        print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
        print(f"F1-Score:  {f1:.4f}")
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        print(f"\nConfusion Matrix:")
        print(f"True Positives:  {tp}")
        print(f"True Negatives:  {tn}")
        print(f"False Positives: {fp}")
        print(f"False Negatives: {fn}")
        
        # ROC AUC
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        print(f"\nROC-AUC: {roc_auc:.4f}")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(y_true, y_pred, target_names=['REAL', 'FAKE']))
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['REAL', 'FAKE'],
                   yticklabels=['REAL', 'FAKE'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png')
        plt.show()
    
    def plot_roc_curve(self, y_true, y_scores):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True)
        plt.savefig('roc_curve.png')
        plt.show()
    
    def show_sample_predictions(self, generator, predictions, predicted_classes, num_samples=5):
        """Show sample predictions with images"""
        # Reset generator
        generator.reset()
        
        # Get batch of images
        images, labels = next(generator)
        
        fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))
        
        for i in range(num_samples):
            img = images[i]
            true_label = "REAL" if labels[i] == 0 else "FAKE"
            pred_label = "REAL" if predicted_classes[i] == 0 else "FAKE"
            confidence = predictions[i][0] if predictions[i][0] > 0.5 else 1 - predictions[i][0]
            
            color = 'green' if true_label == pred_label else 'red'
            
            axes[i].imshow(img)
            axes[i].set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.2f}', 
                            color=color)
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig('sample_predictions.png')
        plt.show()

def compare_models(model_paths, test_dir, img_sizes):
    """
    Compare multiple models
    """
    results = {}
    
    for model_name, model_path in model_paths.items():
        print(f"\n{'='*50}")
        print(f"Evaluating {model_name}")
        print(f"{'='*50}")
        
        evaluator = ModelEvaluator(model_path, test_dir, img_sizes.get(model_name, 224))
        if evaluator.load_model():
            test_generator = evaluator.load_test_data()
            predictions = evaluator.model.predict(test_generator, verbose=0)
            predicted_classes = (predictions > 0.5).astype(int).flatten()
            true_classes = test_generator.classes
            
            accuracy = accuracy_score(true_classes, predicted_classes)
            precision = precision_score(true_classes, predicted_classes)
            recall = recall_score(true_classes, predicted_classes)
            f1 = f1_score(true_classes, predicted_classes)
            
            results[model_name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
    
    # Print comparison
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    print(f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10}")
    print("-"*60)
    
    for model_name, metrics in results.items():
        print(f"{model_name:<20} {metrics['accuracy']:<10.4f} {metrics['precision']:<10.4f} "
              f"{metrics['recall']:<10.4f} {metrics['f1']:<10.4f}")
    
    return results

if __name__ == "__main__":
    # Single model evaluation
    model_path = "modules/module4_detection_model/models/xception_model.h5"
    test_dir = "data/test"
    
    if os.path.exists(model_path) and os.path.exists(test_dir):
        evaluator = ModelEvaluator(model_path, test_dir, img_size=299)
        evaluator.evaluate()
    else:
        print("Model or test directory not found")
        
        # Compare models example
        model_paths = {
            'CNN': 'modules/module4_detection_model/models/cnn_model.h5',
            'EfficientNet': 'modules/module4_detection_model/models/efficientnet_model.h5',
            'Xception': 'modules/module4_detection_model/models/xception_model.h5'
        }
        
        img_sizes = {
            'CNN': 224,
            'EfficientNet': 224,
            'Xception': 299
        }
        
        compare_models(model_paths, test_dir, img_sizes)