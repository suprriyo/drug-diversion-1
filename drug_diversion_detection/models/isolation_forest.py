# trains unsupervised Isolation Forest model for anomaly detection on provider level features.
# Scores providers by their likelihood of being anomalous (potential diverters).
# Produces risk scores (0–100), feature importance, and detailed summaries.
# blue print for isolation forest model training script

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Optional, Tuple
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
import joblib
import os

logger = logging.getLogger(__name__)


class IsolationForestModel:
   
    
    def __init__(self, config: Dict[str, Any] = None):  # constructor
       
        self.config = config or {}
        
        
        model_params = self.config.get('model_params', {})
        self.n_estimators = model_params.get('n_estimators', 100)
        self.contamination = model_params.get('contamination', 0.10)  
        self.random_state = model_params.get('random_state', 42)
        
        
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1  
        )
        
        # Model state
        self.is_trained = False
        self.feature_names: List[str] = []
        self.feature_importance_: Optional[np.ndarray] = None
        self.training_scores_: Optional[np.ndarray] = None
        
    def train(self, feature_matrix: pd.DataFrame) -> Dict[str, Any]:
       
        logger.info("Starting Isolation Forest model training")
        
        
        if feature_matrix.empty:
            raise ValueError("Feature matrix is empty")
        
        
        X = self._prepare_features(feature_matrix)
        
        if X.shape[1] == 0:
            raise ValueError("No valid features found for training")
        
        logger.info(f"Training on {X.shape[0]} providers with {X.shape[1]} features")
        
        # Fit the model
        try:
            self.model.fit(X)
            self.is_trained = True
            
            
            self.feature_names = [col for col in feature_matrix.columns if col != 'provider_id']
            
            
            self.training_scores_ = self.model.decision_function(X)
            
            
            self.feature_importance_ = self._calculate_feature_importance(X)
            
            
            training_summary = self._generate_training_summary(X)
            
            logger.info("Isolation Forest model training completed successfully")
            
            return training_summary
            
        except Exception as e:
            logger.error(f"Error during model training: {str(e)}")
            raise
    
    def predict(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
        
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        logger.info("Generating anomaly predictions")
        
        
        X = self._prepare_features(feature_matrix)
        provider_ids = feature_matrix['provider_id'] if 'provider_id' in feature_matrix.columns else range(len(X))
        
        
        anomaly_labels = self.model.predict(X)  # 1 for normal, -1 for anomaly
        anomaly_scores = self.model.decision_function(X)  # Higher scores = more normal, lower score = more abnormal . It return numeric contionus that represent how isolated the point is from rest of data.
        
        
        is_anomaly = anomaly_labels == -1
        
        
        risk_scores = self._convert_to_risk_scale(anomaly_scores)
        
        
        results = pd.DataFrame({
            'provider_id': provider_ids,
            'anomaly_score': anomaly_scores,
            'risk_score': risk_scores,
            'is_anomaly': is_anomaly
        })
        
        logger.info(f"Generated predictions for {len(results)} providers")
        logger.info(f"Detected {is_anomaly.sum()} anomalies ({is_anomaly.mean():.2%} of providers)")
        
        return results
    
    def _prepare_features(self, feature_matrix: pd.DataFrame) -> np.ndarray:
        
        
        X = feature_matrix.drop('provider_id', axis=1, errors='ignore')
        
        
        X = X.fillna(0)
        
        
        for col in X.columns:
            if X[col].dtype == 'object':
                logger.warning(f"Converting non-numeric column {col} to numeric")
                X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)
        
        
        return X.values
    
    def _convert_to_risk_scale(self, anomaly_scores: np.ndarray) -> np.ndarray:
       
        # Invert scores (lower anomaly score = higher risk)
        inverted_scores = -anomaly_scores
        
        
        min_score = inverted_scores.min()
        max_score = inverted_scores.max()
        
        if max_score == min_score:
            
            risk_scores = np.full_like(inverted_scores, 50.0)
        else:
            risk_scores = 100 * (inverted_scores - min_score) / (max_score - min_score)
        
        return risk_scores
    
    def _calculate_feature_importance(self, X: np.ndarray) -> np.ndarray:
       
        if not self.is_trained:
            return np.zeros(X.shape[1])
        
        logger.info("Calculating feature importance using permutation method")
        
        # Get baseline scores
        baseline_scores = self.model.decision_function(X)
        baseline_mean = np.mean(baseline_scores)
        
        importance_scores = np.zeros(X.shape[1])
        
        
        for i in range(X.shape[1]):
            
            X_permuted = X.copy()
            np.random.shuffle(X_permuted[:, i])
            
            
            permuted_scores = self.model.decision_function(X_permuted)
            permuted_mean = np.mean(permuted_scores)
            
            
            importance_scores[i] = abs(baseline_mean - permuted_mean)
        
        
        if importance_scores.sum() > 0:
            importance_scores = importance_scores / importance_scores.sum()
        
        return importance_scores
    
    def get_feature_importance(self) -> Dict[str, float]:
       
        if not self.is_trained or self.feature_importance_ is None:
            return {}
        
        return dict(zip(self.feature_names, self.feature_importance_))
    
    def _generate_training_summary(self, X: np.ndarray) -> Dict[str, Any]:
       
        summary = {
            'model_type': 'IsolationForest',
            'n_estimators': self.n_estimators,
            'contamination': self.contamination,
            'random_state': self.random_state,
            'n_samples': X.shape[0],
            'n_features': X.shape[1],
            'feature_names': self.feature_names.copy()
        }
        
        if self.training_scores_ is not None:
            summary.update({
                'score_statistics': {
                    'mean': float(np.mean(self.training_scores_)),
                    'std': float(np.std(self.training_scores_)),
                    'min': float(np.min(self.training_scores_)),
                    'max': float(np.max(self.training_scores_)),
                    'median': float(np.median(self.training_scores_))
                }
            })
        
        if self.feature_importance_ is not None:
            # Get top 10 most important features
            importance_dict = self.get_feature_importance()
            sorted_features = sorted(importance_dict.items(), key=lambda x: x[1], reverse=True)
            summary['top_features'] = sorted_features[:10]
        
        return summary
    
    def save_model(self, filepath: str) -> None:
        
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_importance': self.feature_importance_,
            'config': self.config,
            'is_trained': self.is_trained
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
       
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        # Load model and metadata
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.feature_importance_ = model_data['feature_importance']
        self.config = model_data['config']
        self.is_trained = model_data['is_trained']
        
        logger.info(f"Model loaded from {filepath}")
    
    def get_model_info(self) -> Dict[str, Any]:
       
        info = {
            'is_trained': self.is_trained,
            'n_estimators': self.n_estimators,
            'contamination': self.contamination,
            'random_state': self.random_state,
            'n_features': len(self.feature_names) if self.feature_names else 0,
            'feature_names': self.feature_names.copy()
        }
        
        if self.is_trained and self.training_scores_ is not None:
            info['training_score_range'] = {
                'min': float(np.min(self.training_scores_)),
                'max': float(np.max(self.training_scores_))
            }
        
        return info


if __name__ == "__main__":
   
    import sys
    import os
    
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    
    
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    
    print("=" * 60)
    print("ISOLATION FOREST MODEL - STANDALONE TEST")
    print("=" * 60)
    
    try:
        
        from drug_diversion_detection.data import DataLoader
        from drug_diversion_detection.feature_engineering import FeatureEngineer
        from drug_diversion_detection.config import get_config
        
        
        print("1. Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        print(f"   ✓ Loaded {len(data)} data tables with {len(controlled_substances)} controlled substances")
        
        
        print("\n2. Creating feature matrix...")
        config = get_config()
        feature_engineer = FeatureEngineer(config)
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        print(f"   ✓ Feature matrix: {len(feature_matrix)} providers × {len(feature_matrix.columns)-1} features")
        
        
        print("\n3. Testing IsolationForestModel...")
        
        
        print("\n   Testing with DEFAULT configuration:")
        model_default = IsolationForestModel()
        print(f"   - Contamination: {model_default.contamination}")
        print(f"   - N Estimators: {model_default.n_estimators}")
        
        # Train model
        training_results = model_default.train(normalized_features)
        print(f"   ✓ Training completed: {training_results['n_samples']} samples, {training_results['n_features']} features")
        
        
        predictions = model_default.predict(normalized_features)
        anomaly_count = predictions['is_anomaly'].sum()
        print(f"   ✓ Predictions: {anomaly_count} anomalies detected ({anomaly_count/len(predictions)*100:.1f}%)")
        
        
        print("\n   Testing with HIGH-SENSITIVITY configuration:")
        high_sens_config = {
            'model_params': {
                'contamination': 0.15,  # 15% anomalies
                'n_estimators': 150,
                'random_state': 42
            }
        }
        
        model_high_sens = IsolationForestModel(high_sens_config)
        print(f"   - Contamination: {model_high_sens.contamination}")
        print(f"   - N Estimators: {model_high_sens.n_estimators}")
        
        
        training_results_hs = model_high_sens.train(normalized_features)
        predictions_hs = model_high_sens.predict(normalized_features)
        anomaly_count_hs = predictions_hs['is_anomaly'].sum()
        print(f"   ✓ High-sensitivity predictions: {anomaly_count_hs} anomalies ({anomaly_count_hs/len(predictions_hs)*100:.1f}%)")
        
        
        print(f"\n" + "=" * 60)
        print("RESULTS COMPARISON")
        print("=" * 60)
        
        print(f"{'Configuration':<20} {'Anomalies':<10} {'Rate':<8} {'Top Risk Score':<15}")
        print("-" * 60)
        
        default_top_score = predictions['risk_score'].max()
        hs_top_score = predictions_hs['risk_score'].max()
        
        print(f"{'Default':<20} {anomaly_count:<10} {anomaly_count/len(predictions)*100:<7.1f}% {default_top_score:<15.1f}")
        print(f"{'High-Sensitivity':<20} {anomaly_count_hs:<10} {anomaly_count_hs/len(predictions_hs)*100:<7.1f}% {hs_top_score:<15.1f}")
        
        
        print(f"\n" + "=" * 60)
        print("TOP 10 RISKIEST PROVIDERS (High-Sensitivity Model)")
        print("=" * 60)
        
        top_providers = predictions_hs.nlargest(10, 'risk_score')
        print(f"{'Rank':<4} {'Provider ID':<12} {'Risk Score':<12} {'Anomaly Score':<15} {'Is Anomaly':<10}")
        print("-" * 60)
        
        for i, (_, row) in enumerate(top_providers.iterrows(), 1):
            is_anomaly_str = "YES" if row['is_anomaly'] else "NO"
            print(f"{i:<4} {row['provider_id']:<12} {row['risk_score']:<12.2f} {row['anomaly_score']:<15.4f} {is_anomaly_str:<10}")
        
        
        print(f"\n" + "=" * 60)
        print("FEATURE IMPORTANCE (Top 10)")
        print("=" * 60)
        
        feature_importance = model_high_sens.get_feature_importance()
        if feature_importance:
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            for i, (feature, importance) in enumerate(sorted_features[:10], 1):
                feature_display = feature.replace('_', ' ').title()
                print(f"{i:2d}. {feature_display:<35} {importance:.4f}")
        
        
        print(f"\n" + "=" * 60)
        print("MODEL INFORMATION")
        print("=" * 60)
        
        model_info = model_high_sens.get_model_info()
        print(f"Model Type: Isolation Forest")
        print(f"Trained: {model_info['is_trained']}")
        print(f"Features: {model_info['n_features']}")
        print(f"Contamination Rate: {model_info.get('contamination', 'N/A')}")
        print(f"N Estimators: {model_info.get('n_estimators', 'N/A')}")
        
        
        print(f"\n" + "=" * 60)
        print("SAVING RESULTS")
        print("=" * 60)
        
        
        output_file = "isolation_forest_standalone_results.csv"
        predictions_hs.to_csv(output_file, index=False)
        print(f"✓ Predictions saved to: {output_file}")
        
        print(f"\n" + "=" * 60)
        print("ISOLATION FOREST STANDALONE TEST COMPLETED!")
        print("=" * 60)
        print(f"Run 'python -c \"import pandas as pd; print(pd.read_csv('{output_file}').head())\"' to view results")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()