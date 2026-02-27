# modules/module5_result_display/result_formatter.py
"""
Result Formatting Module
Formats prediction results for display
"""

import json
from datetime import datetime

def format_result(prediction, features=None, include_details=True):
    """
    Format prediction result for display
    
    Args:
        prediction: Prediction dict from predictor.py
        features: Feature dict from feature extraction (optional)
        include_details: Whether to include detailed analysis
        
    Returns:
        dict: Formatted result ready for template
    """
    if not prediction.get('success', False):
        return {
            'error': prediction.get('error', 'Unknown error'),
            'success': False
        }
    
    # Basic result
    result = {
        'success': True,
        'verdict': prediction['result'],
        'confidence': prediction['confidence'],
        'raw_score': prediction.get('raw_score', 0),
        'color': get_result_color(prediction['result']),
        'icon': '✅' if prediction['result'] == 'REAL' else '❌',
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'processing_time': f"{prediction.get('processing_time', 0):.2f}s",
        'model_used': prediction.get('model_used', 'unknown')
    }
    
    # Generate confidence bar HTML
    result['confidence_bar'] = generate_confidence_bar(
        prediction['confidence'], 
        prediction['result']
    )
    
    # Add confidence interpretation
    result['confidence_text'] = get_confidence_text(prediction['confidence'])
    
    # Add suggestions based on verdict
    result['suggestions'] = get_suggestions(prediction['result'])
    
    # Add detailed analysis if requested and available
    if include_details and features:
        result['details'] = format_features_for_display(features)
    
    return result

def generate_confidence_bar(confidence, verdict):
    """
    Generate HTML for confidence bar
    
    Args:
        confidence: Confidence percentage (0-100)
        verdict: 'REAL' or 'FAKE'
        
    Returns:
        str: HTML for confidence bar
    """
    # Determine color
    if verdict == 'REAL':
        color = '#4CAF50'  # Green
    else:
        color = '#F44336'  # Red
    
    # Gradient for confidence
    if confidence >= 80:
        gradient = 'linear-gradient(90deg, #4CAF50, #8BC34A)'
    elif confidence >= 60:
        gradient = 'linear-gradient(90deg, #FFC107, #FF9800)'
    else:
        gradient = 'linear-gradient(90deg, #FF9800, #F44336)'
    
    # Generate HTML
    html = f'''
    <div class="confidence-container">
        <div class="confidence-label">
            <span>Confidence: {confidence:.1f}%</span>
            <span class="confidence-verdict">{verdict}</span>
        </div>
        <div class="confidence-bar-bg">
            <div class="confidence-bar-fill" 
                 style="width: {confidence}%; background: {gradient};">
            </div>
        </div>
    </div>
    '''
    
    return html

def get_result_color(verdict):
    """
    Get color code for verdict
    """
    if verdict == 'REAL':
        return '#4CAF50'  # Green
    elif verdict == 'FAKE':
        return '#F44336'  # Red
    else:
        return '#9E9E9E'  # Grey

def get_confidence_text(confidence):
    """
    Get text description of confidence level
    """
    if confidence >= 90:
        return "Very High Confidence"
    elif confidence >= 75:
        return "High Confidence"
    elif confidence >= 60:
        return "Moderate Confidence"
    elif confidence >= 51:
        return "Low Confidence"
    else:
        return "Very Low Confidence / Uncertain"

def get_suggestions(verdict):
    """
    Get suggestions based on verdict
    """
    if verdict == 'REAL':
        return [
            "✅ This image appears to be authentic",
            "📱 No obvious manipulation detected",
            "🔍 You can generally trust this image",
            "⚠️ Still verify the source for important decisions"
        ]
    else:
        return [
            "❌ This image shows signs of AI generation or manipulation",
            "🎭 Look for inconsistencies in lighting and edges",
            "🔍 Check the source before sharing",
            "📸 Request original unmodified version if possible",
            "⚠️ Be cautious - this may be a deepfake"
        ]

def format_features_for_display(features):
    """
    Format feature dictionary for display
    """
    formatted = {}
    
    # Texture features
    if 'lbp_entropy' in features:
        formatted['texture_complexity'] = {
            'value': features['lbp_entropy'],
            'normalized': min(features['lbp_entropy'] / 10, 1.0),
            'description': 'Texture complexity score'
        }
    
    # Noise features
    if 'noise_level' in features:
        formatted['noise_pattern'] = {
            'value': features['noise_level'],
            'normalized': features['noise_level'],
            'description': 'Natural noise presence'
        }
    
    # Artifact features
    artifact_score = features.get('overall_artifact_score', 0)
    formatted['artifact_score'] = {
        'value': artifact_score,
        'normalized': artifact_score,
        'description': 'AI artifact detection score'
    }
    
    return formatted

def result_to_json(result):
    """
    Convert result to JSON format for API
    """
    return json.dumps(result, indent=2)

def create_result_summary(result):
    """
    Create a text summary of the result
    """
    summary = f"""
    ┌─────────────────────────────┐
    │   DEEPFAKE DETECTION RESULT │
    └─────────────────────────────┘
    
    Verdict: {result['verdict']} {result['icon']}
    Confidence: {result['confidence']:.1f}%
    {result['confidence_text']}
    
    Analysis Time: {result.get('processing_time', 'N/A')}
    Model: {result.get('model_used', 'N/A')}
    
    {'─' * 30}
    
    Suggestions:
    """
    
    for suggestion in result.get('suggestions', []):
        summary += f"\n    {suggestion}"
    
    return summary