


import os
import sys
import pandas as pd
import numpy as np
import logging
from datetime import datetime
import json


current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.models.isolation_forest import IsolationForestModel
from drug_diversion_detection.config import get_config


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def train_and_save_model(contamination=0.10, n_estimators=100, model_name="default"):
   
    
    print(f"\n{'='*70}")
    print(f" TRAINING ISOLATION FOREST MODEL: {model_name.upper()}")
    print(f"{'='*70}")
    
    try:
        
        print("1. Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        print(f"  Loaded {len(data)} tables with {len(controlled_substances)} controlled substances")
        
        
        print("\n2. Engineering features...")
        config = get_config()
        feature_engineer = FeatureEngineer(config)
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        
        print(f"   ✓ Feature matrix: {len(feature_matrix)} providers × {len(feature_matrix.columns)-1} features")
        print(f"   ✓ Features: {', '.join([col for col in feature_matrix.columns if col != 'provider_id'][:5])}...")
        
        
        print(f"\n3. Training model with contamination={contamination}, n_estimators={n_estimators}...")
        
        model_config = {
            'model_params': {
                'contamination': contamination,
                'n_estimators': n_estimators,
                'random_state': 42
            }
        }
        
        model = IsolationForestModel(model_config)
        training_results = model.train(normalized_features)
        
        print(f"  Training completed successfully")
        print(f"  Samples: {training_results['n_samples']}")
        print(f"  Features: {training_results['n_features']}")
        
        
        print("\n4. Generating predictions...")
        predictions = model.predict(normalized_features)
        
        anomaly_count = predictions['is_anomaly'].sum()
        anomaly_rate = anomaly_count / len(predictions) * 100
        
        print(f"   Anomalies detected: {anomaly_count} ({anomaly_rate:.1f}%)")
        print(f"    Risk score range: {predictions['risk_score'].min():.1f} - {predictions['risk_score'].max():.1f}")
        
    
        print("\n5. Saving model...")
        
        
        models_dir = "models"
        os.makedirs(models_dir, exist_ok=True)
        
        
        model_file = f"{models_dir}/isolation_forest_{model_name}.pkl"
        model.save_model(model_file)
        print(f"   ✓ Model saved to: {model_file}")
        
        
        print("\n6. Saving predictions...")
        
        results_dir = "results"
        os.makedirs(results_dir, exist_ok=True)
        
        predictions_file = f"{results_dir}/predictions_{model_name}.csv"
        predictions.to_csv(predictions_file, index=False)
        print(f"   ✓ Predictions saved to: {predictions_file}")
        
        
        print("\n7. Saving model metadata...")
        
        metadata = {
            'model_name': model_name,
            'timestamp': datetime.now().isoformat(),
            'model_type': 'IsolationForest',
            'parameters': {
                'contamination': contamination,
                'n_estimators': n_estimators,
                'random_state': 42
            },
            'training_data': {
                'n_samples': training_results['n_samples'],
                'n_features': training_results['n_features'],
                'feature_names': training_results['feature_names']
            },
            'performance': {
                'anomalies_detected': int(anomaly_count),
                'anomaly_rate': float(anomaly_rate),
                'risk_score_stats': {
                    'min': float(predictions['risk_score'].min()),
                    'max': float(predictions['risk_score'].max()),
                    'mean': float(predictions['risk_score'].mean()),
                    'std': float(predictions['risk_score'].std())
                }
            },
            'feature_importance': model.get_feature_importance(),
            'files': {
                'model_file': model_file,
                'predictions_file': predictions_file
            }
        }
        
        metadata_file = f"{results_dir}/model_metadata_{model_name}.json"
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"    Metadata saved to: {metadata_file}")
        
        
        print(f"\n{'='*70}")
        print(f" MODEL TRAINING COMPLETED: {model_name.upper()}")
        print(f"{'='*70}")
        
        print(f"\nModel Performance:")
        print(f"  • Contamination Rate: {contamination} ({contamination*100:.0f}%)")
        print(f"  • Anomalies Detected: {anomaly_count} ({anomaly_rate:.1f}%)")
        print(f"  • Risk Score Range: {predictions['risk_score'].min():.1f} - {predictions['risk_score'].max():.1f}")
        
        print(f"\nFiles Created:")
        print(f"  • Model: {model_file}")
        print(f"  • Predictions: {predictions_file}")
        print(f"  • Metadata: {metadata_file}")
        
        return metadata
        
    except Exception as e:
        logger.error(f"Error during model training: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def main():
    
    
    print(" DRUG DIVERSION DETECTION - MODEL TRAINING")
    print("=" * 70)
    
    # Train different model configurations for experimentation
    models_to_train = [
        {
            'contamination': 0.05,  # it is thresold for isolation forest. more high,more anamolies will be detected
            'n_estimators': 100,
            'model_name': 'conservative',
            'description': 'Conservative model (5% anomalies)'
        },
        {
            'contamination': 0.10,
            'n_estimators': 100,
            'model_name': 'default',
            'description': 'Default model (10% anomalies)'
        },
        {
            'contamination': 0.15,
            'n_estimators': 150,
            'model_name': 'sensitive',
            'description': 'High-sensitivity model (15% anomalies)'
        }
    ]
    
    results = []
    
    for model_config in models_to_train:
        print(f"\n Training {model_config['description']}...")
        
        result = train_and_save_model(
            contamination=model_config['contamination'],
            n_estimators=model_config['n_estimators'],
            model_name=model_config['model_name']
        )
        
        if result:
            results.append(result)
        
        print(f" {model_config['description']} completed!")
    
    
    if results:
        print(f"\n{'='*70}")
        print(" MODEL COMPARISON SUMMARY")
        print(f"{'='*70}")
        
        print(f"{'Model':<15} {'Contamination':<13} {'Anomalies':<10} {'Rate':<8} {'Avg Risk':<10}")
        print("-" * 70)
        
        for result in results:
            model_name = result['model_name']
            contamination = result['parameters']['contamination']
            anomalies = result['performance']['anomalies_detected']
            rate = result['performance']['anomaly_rate']
            avg_risk = result['performance']['risk_score_stats']['mean']
            
            print(f"{model_name:<15} {contamination:<13.2f} {anomalies:<10} {rate:<7.1f}% {avg_risk:<10.1f}")

        
        comparison_file = "results/model_comparison.json"
        with open(comparison_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Comparison saved to: {comparison_file}")
    
    print(f"\n{'='*70}")
    print(" ALL MODELS TRAINED SUCCESSFULLY!")
    print(f"{'='*70}")
    
    print(f"\nNext Steps:")
    print(f"  1. Test models: python test_model.py")
    print(f"  2. Compare performance: python compare_models.py")
    print(f"  3. Use in pipeline: python main.py")

if __name__ == "__main__":
    main()