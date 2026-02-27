# utils/metrics.py
"""
Metrics Calculation Functions
Calculates accuracy, precision, recall, F1, confusion matrix for model evaluation
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report,
    precision_recall_curve, average_precision_score
)
import logging
from datetime import datetime
import json
import os

# Configure logger
logger = logging.getLogger(__name__)

def calculate_accuracy(y_true, y_pred):
    """
    Calculate accuracy score
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        
    Returns:
        float: Accuracy score
    """
    try:
        accuracy = accuracy_score(y_true, y_pred)
        logger.info(f"✅ Accuracy calculated: {accuracy:.4f}")
        return accuracy
    except Exception as e:
        logger.error(f"❌ Error calculating accuracy: {e}")
        return 0.0

def calculate_precision_recall(y_true, y_pred, average='binary'):
    """
    Calculate precision and recall
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        average: Averaging method ('binary', 'macro', 'micro', 'weighted')
        
    Returns:
        tuple: (precision, recall)
    """
    try:
        precision = precision_score(y_true, y_pred, average=average, zero_division=0)
        recall = recall_score(y_true, y_pred, average=average, zero_division=0)
        
        logger.info(f"✅ Precision: {precision:.4f}, Recall: {recall:.4f}")
        return precision, recall
    except Exception as e:
        logger.error(f"❌ Error calculating precision/recall: {e}")
        return 0.0, 0.0

def calculate_f1_score(y_true, y_pred, average='binary'):
    """
    Calculate F1 score
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        average: Averaging method
        
    Returns:
        float: F1 score
    """
    try:
        f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
        logger.info(f"✅ F1 Score: {f1:.4f}")
        return f1
    except Exception as e:
        logger.error(f"❌ Error calculating F1 score: {e}")
        return 0.0

def calculate_confusion_matrix(y_true, y_pred, labels=None):
    """
    Calculate confusion matrix
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        labels: List of label names
        
    Returns:
        dict: Confusion matrix with metadata
    """
    try:
        cm = confusion_matrix(y_true, y_pred)
        
        # Calculate metrics from confusion matrix
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        # Calculate derived metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        result = {
            'matrix': cm.tolist(),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp),
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'specificity': float(specificity),
            'f1_score': float(f1),
            'total_samples': int(tp + tn + fp + fn)
        }
        
        if labels:
            result['labels'] = labels
        
        logger.info(f"✅ Confusion matrix calculated")
        return result
        
    except Exception as e:
        logger.error(f"❌ Error calculating confusion matrix: {e}")
        return {
            'matrix': [[0, 0], [0, 0]],
            'tn': 0, 'fp': 0, 'fn': 0, 'tp': 0,
            'accuracy': 0, 'precision': 0, 'recall': 0, 'f1_score': 0
        }

def calculate_roc_auc(y_true, y_scores):
    """
    Calculate ROC curve and AUC
    
    Args:
        y_true: Ground truth labels
        y_scores: Prediction scores (probabilities)
        
    Returns:
        dict: ROC curve data and AUC
    """
    try:
        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        # Find optimal threshold
        optimal_idx = np.argmax(tpr - fpr)
        optimal_threshold = thresholds[optimal_idx]
        
        logger.info(f"✅ ROC-AUC calculated: {roc_auc:.4f}")
        
        return {
            'fpr': fpr.tolist(),
            'tpr': tpr.tolist(),
            'thresholds': thresholds.tolist(),
            'auc': float(roc_auc),
            'optimal_threshold': float(optimal_threshold)
        }
        
    except Exception as e:
        logger.error(f"❌ Error calculating ROC-AUC: {e}")
        return {
            'fpr': [0, 1],
            'tpr': [0, 1],
            'thresholds': [1, 0],
            'auc': 0.5,
            'optimal_threshold': 0.5
        }

def calculate_precision_recall_curve(y_true, y_scores):
    """
    Calculate precision-recall curve
    
    Args:
        y_true: Ground truth labels
        y_scores: Prediction scores
        
    Returns:
        dict: Precision-recall curve data
    """
    try:
        precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
        avg_precision = average_precision_score(y_true, y_scores)
        
        return {
            'precision': precision.tolist(),
            'recall': recall.tolist(),
            'thresholds': thresholds.tolist() if len(thresholds) > 0 else [],
            'average_precision': float(avg_precision)
        }
        
    except Exception as e:
        logger.error(f"❌ Error calculating PR curve: {e}")
        return {
            'precision': [0, 1],
            'recall': [1, 0],
            'thresholds': [],
            'average_precision': 0.5
        }

def calculate_classification_report(y_true, y_pred, target_names=None):
    """
    Generate classification report
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        target_names: Names of classes
        
    Returns:
        dict: Classification report
    """
    try:
        report = classification_report(
            y_true, y_pred, 
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )
        
        return report
        
    except Exception as e:
        logger.error(f"❌ Error generating classification report: {e}")
        return {}

def calculate_all_metrics(y_true, y_pred, y_scores=None, target_names=None):
    """
    Calculate all metrics at once
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_scores: Prediction scores (for ROC)
        target_names: Names of classes
        
    Returns:
        dict: All metrics
    """
    metrics = {
        'timestamp': datetime.now().isoformat(),
        'accuracy': calculate_accuracy(y_true, y_pred),
        'confusion_matrix': calculate_confusion_matrix(y_true, y_pred, target_names)
    }
    
    # Add precision, recall, f1 for binary classification
    if len(np.unique(y_true)) == 2:
        precision, recall = calculate_precision_recall(y_true, y_pred)
        f1 = calculate_f1_score(y_true, y_pred)
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1_score'] = f1
        
        # Add ROC if scores available
        if y_scores is not None:
            metrics['roc_auc'] = calculate_roc_auc(y_true, y_scores)
            metrics['pr_curve'] = calculate_precision_recall_curve(y_true, y_scores)
    
    # Add classification report
    metrics['classification_report'] = calculate_classification_report(
        y_true, y_pred, target_names
    )
    
    # Add sample counts
    metrics['total_samples'] = len(y_true)
    metrics['positive_samples'] = int(np.sum(y_true))
    metrics['negative_samples'] = int(len(y_true) - np.sum(y_true))
    
    return metrics

class ModelMetrics:
    """
    Class to track and store model metrics over time
    """
    
    def __init__(self, model_name, save_dir='metrics'):
        self.model_name = model_name
        self.save_dir = save_dir
        self.history = []
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
    
    def add_epoch_metrics(self, epoch, train_metrics, val_metrics=None):
        """
        Add metrics for one epoch
        """
        record = {
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'train': train_metrics,
            'validation': val_metrics
        }
        
        self.history.append(record)
        
        # Auto-save after each epoch
        self.save()
    
    def get_best_epoch(self, metric='accuracy', mode='max'):
        """
        Get best epoch based on metric
        """
        if not self.history:
            return None
        
        best_idx = 0
        best_value = self.history[0].get('validation', {}).get(metric, 0)
        
        for i, record in enumerate(self.history):
            val = record.get('validation', {}).get(metric, 0)
            
            if mode == 'max' and val > best_value:
                best_value = val
                best_idx = i
            elif mode == 'min' and val < best_value:
                best_value = val
                best_idx = i
        
        return self.history[best_idx]
    
    def save(self, filename=None):
        """
        Save metrics to file
        """
        if filename is None:
            filename = f"{self.model_name}_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        filepath = os.path.join(self.save_dir, filename)
        
        data = {
            'model_name': self.model_name,
            'history': self.history,
            'last_updated': datetime.now().isoformat()
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        
        logger.info(f"✅ Metrics saved to {filepath}")
        return filepath
    
    def load(self, filepath):
        """
        Load metrics from file
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.model_name = data['model_name']
        self.history = data['history']
        
        logger.info(f"✅ Metrics loaded from {filepath}")
        return self
    
    def get_summary(self):
        """
        Get summary statistics
        """
        if not self.history:
            return {}
        
        final_metrics = self.history[-1]
        
        summary = {
            'model_name': self.model_name,
            'epochs': len(self.history),
            'final_train_accuracy': final_metrics.get('train', {}).get('accuracy', 0),
            'final_val_accuracy': final_metrics.get('validation', {}).get('accuracy', 0),
            'best_val_accuracy': self.get_best_epoch('accuracy', 'max').get('validation', {}).get('accuracy', 0)
        }
        
        return summary

class MetricsVisualizer:
    """
    Class to visualize metrics
    """
    
    def __init__(self, save_dir='static/metrics_plots'):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8-darkgrid')
    
    def plot_confusion_matrix(self, cm_data, title="Confusion Matrix", save_path=None):
        """
        Plot confusion matrix
        """
        plt.figure(figsize=(8, 6))
        
        cm = np.array(cm_data['matrix'])
        labels = cm_data.get('labels', ['REAL', 'FAKE'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels)
        
        plt.title(title, fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        # Add metrics text
        metrics_text = f"Accuracy: {cm_data['accuracy']:.3f}\n"
        metrics_text += f"Precision: {cm_data['precision']:.3f}\n"
        metrics_text += f"Recall: {cm_data['recall']:.3f}\n"
        metrics_text += f"F1-Score: {cm_data['f1_score']:.3f}"
        
        plt.text(1.5, -0.5, metrics_text,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.2),
                fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            full_path = os.path.join(self.save_dir, save_path)
            plt.savefig(full_path, dpi=100, bbox_inches='tight')
            logger.info(f"✅ Confusion matrix saved to {full_path}")
        
        plt.show()
        
    def plot_roc_curve(self, roc_data, title="ROC Curve", save_path=None):
        """
        Plot ROC curve
        """
        plt.figure(figsize=(8, 6))
        
        plt.plot(roc_data['fpr'], roc_data['tpr'], 
                color='darkorange', lw=2,
                label=f"ROC curve (AUC = {roc_data['auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
                label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Mark optimal threshold
        if 'optimal_threshold' in roc_data:
            opt_idx = np.argmin(np.abs(np.array(roc_data['thresholds']) - roc_data['optimal_threshold']))
            opt_fpr = roc_data['fpr'][opt_idx]
            opt_tpr = roc_data['tpr'][opt_idx]
            
            plt.plot(opt_fpr, opt_tpr, 'ro', markersize=8,
                    label=f"Optimal threshold = {roc_data['optimal_threshold']:.2f}")
            plt.legend()
        
        plt.tight_layout()
        
        if save_path:
            full_path = os.path.join(self.save_dir, save_path)
            plt.savefig(full_path, dpi=100, bbox_inches='tight')
            logger.info(f"✅ ROC curve saved to {full_path}")
        
        plt.show()
    
    def plot_precision_recall_curve(self, pr_data, title="Precision-Recall Curve", save_path=None):
        """
        Plot precision-recall curve
        """
        plt.figure(figsize=(8, 6))
        
        plt.plot(pr_data['recall'], pr_data['precision'],
                color='green', lw=2,
                label=f"PR curve (AP = {pr_data['average_precision']:.3f})")
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title(title, fontsize=16, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            full_path = os.path.join(self.save_dir, save_path)
            plt.savefig(full_path, dpi=100, bbox_inches='tight')
            logger.info(f"✅ PR curve saved to {full_path}")
        
        plt.show()
    
    def plot_training_history(self, history, metrics=['accuracy', 'loss'], save_path=None):
        """
        Plot training history
        """
        n_metrics = len(metrics)
        fig, axes = plt.subplots(1, n_metrics, figsize=(6*n_metrics, 5))
        
        if n_metrics == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            # Plot training
            if f'train_{metric}' in history:
                axes[i].plot(history[f'train_{metric}'], 
                           label=f'Training {metric}', 
                           color='blue', lw=2)
            
            # Plot validation
            if f'val_{metric}' in history:
                axes[i].plot(history[f'val_{metric}'], 
                           label=f'Validation {metric}', 
                           color='red', lw=2)
            
            axes[i].set_xlabel('Epoch', fontsize=12)
            axes[i].set_ylabel(metric.capitalize(), fontsize=12)
            axes[i].set_title(f'{metric.capitalize()} over Epochs', fontsize=14, fontweight='bold')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            full_path = os.path.join(self.save_dir, save_path)
            plt.savefig(full_path, dpi=100, bbox_inches='tight')
            logger.info(f"✅ Training history saved to {full_path}")
        
        plt.show()
    
    def plot_all_metrics(self, metrics, model_name="Model"):
        """
        Plot all metrics in one figure
        """
        fig = plt.figure(figsize=(15, 10))
        
        # Confusion Matrix
        ax1 = plt.subplot(2, 2, 1)
        cm = np.array(metrics['confusion_matrix']['matrix'])
        labels = metrics['confusion_matrix'].get('labels', ['REAL', 'FAKE'])
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=labels, yticklabels=labels, ax=ax1)
        ax1.set_title('Confusion Matrix', fontweight='bold')
        ax1.set_ylabel('True')
        ax1.set_xlabel('Predicted')
        
        # Metrics Bar Chart
        ax2 = plt.subplot(2, 2, 2)
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
        values = [metrics.get(m, 0) for m in metrics_to_plot]
        colors = ['#4CAF50', '#2196F3', '#FF9800', '#9C27B0']
        
        bars = ax2.bar(metrics_to_plot, values, color=colors)
        ax2.set_ylim([0, 1])
        ax2.set_title('Performance Metrics', fontweight='bold')
        ax2.set_ylabel('Score')
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # ROC Curve
        ax3 = plt.subplot(2, 2, 3)
        if 'roc_auc' in metrics:
            roc = metrics['roc_auc']
            ax3.plot(roc['fpr'], roc['tpr'], 'b-', lw=2,
                    label=f"AUC = {roc['auc']:.3f}")
            ax3.plot([0, 1], [0, 1], 'r--', lw=1, label='Random')
            ax3.set_xlim([0, 1])
            ax3.set_ylim([0, 1])
            ax3.set_xlabel('False Positive Rate')
            ax3.set_ylabel('True Positive Rate')
            ax3.set_title('ROC Curve', fontweight='bold')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
        
        # Sample Distribution
        ax4 = plt.subplot(2, 2, 4)
        sample_counts = [
            metrics['confusion_matrix']['tp'],
            metrics['confusion_matrix']['tn'],
            metrics['confusion_matrix']['fp'],
            metrics['confusion_matrix']['fn']
        ]
        sample_labels = ['True Pos', 'True Neg', 'False Pos', 'False Neg']
        sample_colors = ['#4CAF50', '#2196F3', '#FF9800', '#F44336']
        
        ax4.pie(sample_counts, labels=sample_labels, colors=sample_colors,
               autopct='%1.1f%%', startangle=90)
        ax4.set_title('Sample Distribution', fontweight='bold')
        
        plt.suptitle(f'{model_name} - Comprehensive Evaluation', 
                    fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        # Save
        save_path = os.path.join(self.save_dir, f"{model_name}_all_metrics.png")
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        logger.info(f"✅ All metrics plot saved to {save_path}")
        
        plt.show()