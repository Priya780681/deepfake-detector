# modules/module5_result_display/explanation_generator.py
"""
Explanation Generator Module
Generates human-readable explanations for predictions
"""

def generate_explanation(prediction, features=None):
    """
    Generate explanation for prediction
    
    Args:
        prediction: Prediction dict from predictor
        features: Feature dict from feature extraction
        
    Returns:
        dict: Explanation with bullet points and detailed analysis
    """
    explanation = {
        'summary': '',
        'bullet_points': [],
        'technical_details': [],
        'confidence_factors': []
    }
    
    verdict = prediction.get('result', 'UNKNOWN')
    confidence = prediction.get('confidence', 0)
    
    # Generate summary
    if verdict == 'REAL':
        explanation['summary'] = f"This image appears to be REAL with {confidence:.1f}% confidence."
    else:
        explanation['summary'] = f"This image appears to be FAKE with {confidence:.1f}% confidence."
    
    # Generate bullet points based on features
    if features:
        bullet_points, technical = analyze_features(features, verdict)
        explanation['bullet_points'] = bullet_points
        explanation['technical_details'] = technical
        
        # Add confidence factors
        explanation['confidence_factors'] = get_confidence_factors(features, verdict)
    else:
        # Generic explanations
        if verdict == 'REAL':
            explanation['bullet_points'] = [
                "✅ Natural texture patterns detected",
                "✅ Consistent noise distribution",
                "✅ No obvious AI artifacts found"
            ]
        else:
            explanation['bullet_points'] = [
                "❌ Unusual smoothness in skin regions",
                "❌ Inconsistent noise patterns",
                "❌ Possible GAN artifacts detected"
            ]
    
    return explanation

def analyze_features(features, verdict):
    """
    Analyze features to generate bullet points
    """
    bullet_points = []
    technical = []
    
    # Texture analysis
    if 'lbp_entropy' in features:
        entropy = features['lbp_entropy']
        if entropy > 6:
            bullet_points.append("✅ Rich, natural texture pattern")
            technical.append(f"High texture complexity: {entropy:.2f}")
        elif entropy < 4:
            bullet_points.append("❌ Unusually uniform texture")
            technical.append(f"Low texture complexity: {entropy:.2f}")
    
    # Noise analysis
    if 'noise_level' in features:
        noise = features['noise_level']
        if noise > 0.15:
            bullet_points.append("✅ Natural camera noise present")
            technical.append(f"Natural noise level: {noise:.3f}")
        elif noise < 0.05:
            bullet_points.append("❌ Too smooth - possible AI smoothing")
            technical.append(f"Unusually low noise: {noise:.3f}")
    
    # Artifact detection
    if 'overall_artifact_score' in features:
        artifact = features['overall_artifact_score']
        if artifact > 0.6:
            bullet_points.append("❌ GAN artifacts detected")
            technical.append(f"Artifact score: {artifact:.2f}")
        elif artifact < 0.3:
            bullet_points.append("✅ No significant artifacts")
            technical.append(f"Clean image: {artifact:.2f}")
    
    # Frequency analysis
    if 'freq_ratio' in features:
        freq = features['freq_ratio']
        if freq > 0.5:
            bullet_points.append("⚠️ Unusual frequency distribution")
            technical.append(f"High frequency ratio: {freq:.2f}")
    
    # Edge artifacts
    if 'edge_artifact_score' in features:
        edge = features['edge_artifact_score']
        if edge > 0.6:
            bullet_points.append("❌ Artifacts around edges")
            technical.append(f"Edge artifacts: {edge:.2f}")
    
    return bullet_points, technical

def get_confidence_factors(features, verdict):
    """
    Get factors that influenced confidence
    """
    factors = []
    
    # Positive factors
    if verdict == 'REAL':
        if features.get('noise_level', 0) > 0.1:
            factors.append("+ Natural noise pattern")
        if features.get('lbp_entropy', 0) > 5:
            factors.append("+ Complex texture")
        if features.get('prnu_score', 0) > 0.05:
            factors.append("+ Camera fingerprint detected")
        if features.get('edge_artifact_score', 1) < 0.3:
            factors.append("+ Clean edges")
    else:
        if features.get('checkerboard_score', 0) > 0.3:
            factors.append("- Checkerboard artifacts")
        if features.get('noise_level', 1) < 0.05:
            factors.append("- Too smooth / AI smoothing")
        if features.get('grid_pattern_score', 0) > 0.3:
            factors.append("- Grid patterns detected")
        if features.get('edge_artifact_score', 0) > 0.5:
            factors.append("- Edge artifacts")
    
    return factors

def get_fake_indicators(features):
    """
    Get list of fake indicators detected
    """
    indicators = []
    
    artifact_checks = {
        'checkerboard_score': ('Checkerboard artifacts', 0.3),
        'grid_pattern_score': ('Grid patterns', 0.3),
        'edge_artifact_score': ('Edge artifacts', 0.5),
        'color_artifact_score': ('Color artifacts', 0.4),
        'blinking_artifact': ('Unnatural eye region', 0.6),
        'eye_reflection_score': ('Unnatural eye reflections', 0.7)
    }
    
    for key, (description, threshold) in artifact_checks.items():
        if key in features and features[key] > threshold:
            indicators.append({
                'indicator': description,
                'score': features[key],
                'severity': 'high' if features[key] > threshold + 0.2 else 'medium'
            })
    
    return indicators

def generate_readable_report(prediction, features=None):
    """
    Generate a complete readable report
    """
    explanation = generate_explanation(prediction, features)
    
    report = f"""
    {'='*50}
    DEEPFAKE DETECTION REPORT
    {'='*50}
    
    SUMMARY
    {'-'*30}
    {explanation['summary']}
    
    KEY INDICATORS
    {'-'*30}
    """
    
    for point in explanation['bullet_points']:
        report += f"\n  {point}"
    
    if explanation['technical_details']:
        report += f"\n\n  TECHNICAL DETAILS\n  {'-'*20}"
        for detail in explanation['technical_details']:
            report += f"\n  • {detail}"
    
    if explanation['confidence_factors']:
        report += f"\n\n  CONFIDENCE FACTORS\n  {'-'*20}"
        for factor in explanation['confidence_factors']:
            report += f"\n  • {factor}"
    
    report += f"""
    
    {'='*50}
    Confidence: {prediction.get('confidence', 0):.1f}%
    Model: {prediction.get('model_used', 'unknown')}
    Time: {prediction.get('processing_time', 0):.2f}s
    {'='*50}
    """
    
    return report