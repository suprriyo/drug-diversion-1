import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Dict, Tuple, List, Optional
import logging
import joblib
from dataclasses import dataclass

@dataclass
class ProviderRiskAssessment:
    """Data class for provider risk assessment results."""
    provider_id: int
    risk_score: float  # Normalized 0-100 risk score
    model_score: float  # Raw Isolation Forest anomaly score
    anomaly_flag: bool  # Binary classification result

class DiversionDetector:
    """
    Isolation Forest-based anomaly detection for provider diversion patterns.
    Implements Requirements 3.1, 3.2, 3.3, 3.4 from the specification.
    """
    
    def __init__(self, contamination: float = 0.1, n_estimators: int = 100, 
                 max_samples: str = 'auto', random_state: int = 42):
        """
        Initialize the Diversion Detector.
        
        Args:
            contamination: Expected proportion of anomalies (default: 0.1)
            n_estimators: Number of isolation trees (default: 100)
            max_samples: Number of samples to draw for each tree (default: 'auto')
            random_state: Random seed for reproducibility (default: 42)
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        
        self.model = None
        self.is_fitted = False
        self.feature_names = None
        self.logger = logging.getLogger(__name__)
        
        self.logger.info(f"Initialized DiversionDetector with contamination={contamination}, "
                        f"n_estimators={n_estimators}, random_state={random_state}")
    
    def fit_isolation_forest(self, scaled_features: np.ndarray, 
                           feature_names: Optional[List[str]] = None) -> IsolationForest:
        """
        Train Isolation Forest model on scaled provider features.
        Implements Requirement 3.1: Train Isolation Forest on scaled provider feature matrix.
        
        Args:
            scaled_features: Scaled feature matrix (n_providers x n_features)
            feature_names: Optional list of feature names for interpretation
            
        Returns:
            Fitted IsolationForest model
            
        Raises:
            ValueError: If insufficient data for training
        """
        self.logger.info("Training Isolation Forest model...")
        
        # Validate input data
        if scaled_features.shape[0] < 10:
            raise ValueError(f"Insufficient providers for training: {scaled_features.shape[0]} "
                           f"(minimum: 10)")
        
        if scaled_features.shape[1] == 0:
            raise ValueError("No features provided for training")
        
        # Check for invalid values
        if np.any(np.isnan(scaled_features)):
            raise ValueError("NaN values found in scaled features")
        
        if np.any(np.isinf(scaled_features)):
            raise ValueError("Infinite values found in scaled features")
        
        # Initialize and fit the model
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            random_state=self.random_state,
            n_jobs=-1  # Use all available cores
        )
        
        # Fit the model
        self.model.fit(scaled_features)
        self.is_fitted = True
        self.feature_names = feature_names
        
        self.logger.info(f"Successfully trained Isolation Forest on {scaled_features.shape[0]} "
                        f"providers with {scaled_features.shape[1]} features")
        
        return self.model
    
    def predict_anomalies(self, scaled_features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
      
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not fitted. Call fit_isolation_forest() first.")
        
        self.logger.info(f"Generating anomaly predictions for {scaled_features.shape[0]} providers...")
        
        # Validate input
        if np.any(np.isnan(scaled_features)):
            raise ValueError("NaN values found in input features")
        
        if np.any(np.isinf(scaled_features)):
            raise ValueError("Infinite values found in input features")
        
        # Generate predictions and scores
        anomaly_predictions = self.model.predict(scaled_features)
        anomaly_scores = self.model.score_samples(scaled_features)
        
        # Log results
        n_anomalies = np.sum(anomaly_predictions == -1)
        anomaly_rate = n_anomalies / len(anomaly_predictions)
        
        self.logger.info(f"Anomaly detection results:")
        self.logger.info(f"  - Total providers: {len(anomaly_predictions)}")
        self.logger.info(f"  - Detected anomalies: {n_anomalies}")
        self.logger.info(f"  - Anomaly rate: {anomaly_rate:.1%}")
        self.logger.info(f"  - Score range: [{anomaly_scores.min():.3f}, {anomaly_scores.max():.3f}]")
        
        return anomaly_predictions, anomaly_scores
    
    def calculate_risk_scores(self, anomaly_scores: np.ndarray) -> np.ndarray:
        
        self.logger.info("Converting anomaly scores to risk scores...")
        
        # Isolation Forest scores are typically in range [-0.5, 0.5]
        # Lower scores indicate more anomalous behavior
        
        # Invert scores so higher values indicate higher risk
        inverted_scores = -anomaly_scores
        
        # Normalize to 0-100 range using min-max scaling
        min_score = inverted_scores.min()
        max_score = inverted_scores.max()
        
        if max_score == min_score:
            # All scores are the same - assign medium risk
            risk_scores = np.full_like(inverted_scores, 50.0)
            self.logger.warning("All anomaly scores are identical - assigning medium risk (50)")
        else:
            # Scale to 0-100 range
            risk_scores = 100 * (inverted_scores - min_score) / (max_score - min_score)
        
        # Ensure scores are in valid range
        risk_scores = np.clip(risk_scores, 0.0, 100.0)
        
        self.logger.info(f"Risk score statistics:")
        self.logger.info(f"  - Mean: {risk_scores.mean():.1f}")
        self.logger.info(f"  - Std: {risk_scores.std():.1f}")
        self.logger.info(f"  - Range: [{risk_scores.min():.1f}, {risk_scores.max():.1f}]")
        
        return risk_scores
    
    def detect_provider_anomalies(self, scaled_features: np.ndarray, 
                                 provider_ids: np.ndarray,
                                 feature_names: Optional[List[str]] = None) -> List[ProviderRiskAssessment]:
       
        self.logger.info("Starting complete anomaly detection pipeline...")
        
        # Validate inputs
        if len(scaled_features) != len(provider_ids):
            raise ValueError("Mismatch between features and provider IDs")
        
        # Step 1: Train the model
        self.fit_isolation_forest(scaled_features, feature_names)
        
        # Step 2: Generate predictions and scores
        anomaly_predictions, anomaly_scores = self.predict_anomalies(scaled_features)
        
        # Step 3: Calculate risk scores
        risk_scores = self.calculate_risk_scores(anomaly_scores)
        
        # Step 4: Create assessment objects
        assessments = []
        for i, provider_id in enumerate(provider_ids):
            assessment = ProviderRiskAssessment(
                provider_id=int(provider_id),
                risk_score=float(risk_scores[i]),
                model_score=float(anomaly_scores[i]),
                anomaly_flag=bool(anomaly_predictions[i] == -1)
            )
            assessments.append(assessment)
        
        # Sort by risk score (highest first)
        assessments.sort(key=lambda x: x.risk_score, reverse=True)
        
        self.logger.info(f"Completed anomaly detection for {len(assessments)} providers")
        
        return assessments
    
    def get_feature_importance(self, scaled_features: np.ndarray, 
                              n_samples: int = 1000) -> Dict[str, float]:
        
        if not self.is_fitted or self.model is None:
            raise ValueError("Model not fitted. Call fit_isolation_forest() first.")
        
        if self.feature_names is None:
            self.logger.warning("No feature names provided - using indices")
            feature_names = [f"feature_{i}" for i in range(scaled_features.shape[1])]
        else:
            feature_names = self.feature_names
        
        self.logger.info("Calculating feature importance...")
        
        # Sample data for efficiency
        n_samples = min(n_samples, scaled_features.shape[0])
        sample_indices = np.random.choice(scaled_features.shape[0], n_samples, replace=False)
        sample_features = scaled_features[sample_indices]
        
        # Get baseline scores
        baseline_scores = self.model.score_samples(sample_features)
        baseline_mean = baseline_scores.mean()
        
        # Calculate importance by permuting each feature
        importance_scores = {}
        
        for i, feature_name in enumerate(feature_names):
            # Create permuted version
            permuted_features = sample_features.copy()
            np.random.shuffle(permuted_features[:, i])
            
            # Get scores with permuted feature
            permuted_scores = self.model.score_samples(permuted_features)
            permuted_mean = permuted_scores.mean()
            
            # Importance is the change in mean score
            importance = abs(baseline_mean - permuted_mean)
            importance_scores[feature_name] = importance
        
        # Normalize importance scores
        total_importance = sum(importance_scores.values())
        if total_importance > 0:
            importance_scores = {k: v/total_importance for k, v in importance_scores.items()}
        
        # Sort by importance
        importance_scores = dict(sorted(importance_scores.items(), 
                                      key=lambda x: x[1], reverse=True))
        
        self.logger.info(f"Top 5 most important features:")
        for i, (feature, importance) in enumerate(list(importance_scores.items())[:5]):
            self.logger.info(f"  {i+1}. {feature}: {importance:.3f}")
        
        return importance_scores
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted or self.model is None:
            raise ValueError("No trained model to save")
        
        model_data = {
            'model': self.model,
            'contamination': self.contamination,
            'n_estimators': self.n_estimators,
            'max_samples': self.max_samples,
            'random_state': self.random_state,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }
        
        joblib.dump(model_data, filepath)
        self.logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.contamination = model_data['contamination']
        self.n_estimators = model_data['n_estimators']
        self.max_samples = model_data['max_samples']
        self.random_state = model_data['random_state']
        self.feature_names = model_data['feature_names']
        self.is_fitted = model_data['is_fitted']
        
        self.logger.info(f"Model loaded from {filepath}")
    
    def export_results_to_csv(self, assessments: List[ProviderRiskAssessment], 
                             filepath: str) -> None:
        """
        Export provider risk assessments to CSV file.
        
        Args:
            assessments: List of ProviderRiskAssessment objects
            filepath: Output CSV file path
        """
        # Convert to DataFrame
        results_data = []
        for assessment in assessments:
            results_data.append({
                'provider_id': assessment.provider_id,
                'risk_score': round(assessment.risk_score, 2),
                'model_score': round(assessment.model_score, 4),
                'anomaly_flag': assessment.anomaly_flag
            })
        
        results_df = pd.DataFrame(results_data)
        results_df.to_csv(filepath, index=False)
        
        self.logger.info(f"Exported {len(results_data)} provider assessments to {filepath}")
        
        # Log summary statistics
        high_risk_count = len([a for a in assessments if a.risk_score >= 80])
        medium_risk_count = len([a for a in assessments if 50 <= a.risk_score < 80])
        low_risk_count = len([a for a in assessments if a.risk_score < 50])
        
        self.logger.info(f"Risk distribution:")
        self.logger.info(f"  - High risk (>=80): {high_risk_count}")
        self.logger.info(f"  - Medium risk (50-79): {medium_risk_count}")
        self.logger.info(f"  - Low risk (<50): {low_risk_count}")


if __name__ == "__main__":
  
    logging.basicConfig(level=logging.INFO)
    
   
    np.random.seed(42)
    n_providers = 200
    n_features = 12
    
  
    normal_features = np.random.normal(0, 1, (int(n_providers * 0.9), n_features))
    
 
    anomalous_features = np.random.normal(2, 1.5, (int(n_providers * 0.1), n_features))
    
   
    all_features = np.vstack([normal_features, anomalous_features])
    provider_ids = np.arange(1, n_providers + 1)
    
   
    feature_names = [
        'cs_total_admins', 'late_night_ratio', 'cancelled_admin_pct', 'waste_ratio',
        'dose_escalation_pct', 'missing_cosign_pct', 'adc_only_pull_pct', 
        'pain_not_decreased_pct', 'qty_excess_ratio', 'delay_mean',
        'post_discharge_pull_pct', 'waste_volume_total'
    ]
    
    print(f"Testing with {n_providers} providers and {n_features} features")
    print(f"Expected anomalies: {int(n_providers * 0.1)}")
    
    # Initialize detector
    detector = DiversionDetector(contamination=0.1, random_state=42)
    
    # Run complete detection pipeline
    assessments = detector.detect_provider_anomalies(
        all_features, provider_ids, feature_names
    )
    
    # Show results
    print(f"\nTop 10 highest risk providers:")
    for i, assessment in enumerate(assessments[:10]):
        print(f"{i+1:2d}. Provider {assessment.provider_id}: "
              f"Risk={assessment.risk_score:.1f}, "
              f"Score={assessment.model_score:.3f}, "
              f"Anomaly={assessment.anomaly_flag}")
    
    # Calculate feature importance
    importance = detector.get_feature_importance(all_features)
    print(f"\nFeature importance:")
    for feature, imp in list(importance.items())[:5]:
        print(f"  {feature}: {imp:.3f}")
    
    
    detector.export_results_to_csv(assessments, 'provider_risk_assessments.csv')
    
    
    detector.save_model('diversion_detector_model.pkl')
    
    print("\nAnomaly detection test completed successfully!")