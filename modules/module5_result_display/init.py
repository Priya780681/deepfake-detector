# modules/module5_result_display/__init__.py
from .result_formatter import format_result, generate_confidence_bar, get_result_color
from .explanation_generator import generate_explanation, get_fake_indicators

__all__ = [
    'format_result', 'generate_confidence_bar', 'get_result_color',
    'generate_explanation', 'get_fake_indicators'
]