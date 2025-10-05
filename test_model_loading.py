#!/usr/bin/env python3
"""
Test script to verify the trained Isolation Forest model can be loaded and used.
"""

import pandas as pd
import numpy as np
from anomaly_detector import DiversionDetector

def test_model_loading():
    """Test loading and using the saved model."""
    print("Testing model loading and prediction...")
    
    # Load the saved model
    detector = DiversionDetector()
    detector.load_model('diversion_isolation_forest_model.pkl')
    
    print(f"Model loaded successfully!")
    print(f"Model parameters:")
    print(f"  - Contamination: {detector.contamination}")
    print(f"  - N estimators: {detector.n_estimators}")
    print(f"  - Random state: {detector.random_state}")
    print(f"  - Is fitted: {detector.is_fitted}")
    print(f"  - Feature names: {detector.feature_names}")
    
    # Create some test data (same structure as training)
    np.random.seed(123)
    test_features = np.random.normal(0, 1, (10, 11))  # 10 providers, 11 features
    test_provider_ids = np.array([9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008, 9009, 9010])
    
    # Make predictions
    predictions, scores = detector.predict_anomalies(test_features)
    risk_scores = detector.calculate_risk_scores(scores)
    
    print(f"\nTest predictions for 10 new providers:")
    for i, provider_id in enumerate(test_provider_ids):
        print(f"  Provider {provider_id}: Risk={risk_scores[i]:.1f}, "
              f"Score={scores[i]:.3f}, Anomaly={predictions[i] == -1}")
    
    print("\nModel loading and prediction test completed successfully!")

if __name__ == "__main__":
    test_model_loading()