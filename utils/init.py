# utils/__init__.py
"""
Utility Functions Package
Contains helper functions for file operations and metrics calculation
"""

from .file_utils import (
    ensure_dir_exists,
    safe_file_delete,
    get_file_info,
    cleanup_old_files,
    get_file_size_str,
    is_allowed_file,
    generate_unique_filename,
    save_uploaded_file
)

from .metrics import (
    calculate_accuracy,
    calculate_precision_recall,
    calculate_f1_score,
    calculate_confusion_matrix,
    calculate_roc_auc,
    ModelMetrics,
    MetricsVisualizer
)

__all__ = [
    # File utils
    'ensure_dir_exists',
    'safe_file_delete',
    'get_file_info',
    'cleanup_old_files',
    'get_file_size_str',
    'is_allowed_file',
    'generate_unique_filename',
    'save_uploaded_file',
    
    # Metrics
    'calculate_accuracy',
    'calculate_precision_recall',
    'calculate_f1_score',
    'calculate_confusion_matrix',
    'calculate_roc_auc',
    'ModelMetrics',
    'MetricsVisualizer'
]