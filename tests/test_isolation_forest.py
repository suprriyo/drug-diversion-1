"""
Standalone script to test and view Isolation Forest model results.
"""

import pandas as pd
import numpy as np
import sys
import os


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.models import IsolationForestModel
from drug_diversion_detection.config import get_config


def test_isolation_forest():
   
    
    print("=" * 60)
    print("ISOLATION FOREST MODEL TEST")
    print("=" * 60)
    
    try:
        
        print("1. Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        print(f"    Loaded {len(data)} data tables")
        print(f"   Found {len(controlled_substances)} controlled substances")
        
        
        print("\n2. Creating feature matrix...")
        config = get_config()
        feature_engineer = FeatureEngineer(config)
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        print(f"   ✓ Created feature matrix: {len(feature_matrix)} providers, {len(feature_matrix.columns)-1} features")
        
        # 3. Train Isolation Forest model
        print("\n3. Training Isolation Forest model...")
        ml_model = IsolationForestModel(config)
        training_results = ml_model.train(normalized_features)
        
        print("   ✓ Model Training Results:")
        print(f"     - Samples: {training_results['n_samples']}")
        print(f"     - Features: {training_results['n_features']}")
        print(f"     - Contamination: {ml_model.contamination}")
        print(f"     - N Estimators: {ml_model.n_estimators}")
        
        # 4. Generate predictions
        print("\n4. Generating ML predictions...")
        ml_predictions = ml_model.predict(normalized_features)
        
        anomaly_count = ml_predictions['is_anomaly'].sum()
        anomaly_rate = anomaly_count / len(ml_predictions) * 100
        
        print(f"   ✓ Predictions generated for {len(ml_predictions)} providers")
        print(f"   ✓ Anomalies detected: {anomaly_count} ({anomaly_rate:.1f}%)")
        
        
        print("\n" + "=" * 60)
        print("ISOLATION FOREST MODEL SCORES")
        print("=" * 60)
        
        
        results_sorted = ml_predictions.sort_values('risk_score', ascending=False)
        
        print("\nTOP 15 PROVIDERS BY ML MODEL SCORE:")
        print("-" * 50)
        print(f"{'Rank':<4} {'Provider':<10} {'Risk Score':<12} {'Anomaly Score':<15} {'Is Anomaly':<10}")
        print("-" * 50)
        
        for i, (idx, row) in enumerate(results_sorted.head(15).iterrows(), 1):
            provider_id = row['provider_id']
            risk_score = row['risk_score']
            anomaly_score = row['anomaly_score']
            is_anomaly = "YES" if row['is_anomaly'] else "NO"
            
            print(f"{i:<4} {provider_id:<10} {risk_score:<12.2f} {anomaly_score:<15.4f} {is_anomaly:<10}")
        
       
        print(f"\n" + "=" * 60)
        print("MODEL STATISTICS")
        print("=" * 60)
        
        print(f"Risk Score Statistics:")
        print(f"  - Mean: {ml_predictions['risk_score'].mean():.2f}")
        print(f"  - Median: {ml_predictions['risk_score'].median():.2f}")
        print(f"  - Std Dev: {ml_predictions['risk_score'].std():.2f}")
        print(f"  - Min: {ml_predictions['risk_score'].min():.2f}")
        print(f"  - Max: {ml_predictions['risk_score'].max():.2f}")
        
        print(f"\nAnomaly Score Statistics:")
        print(f"  - Mean: {ml_predictions['anomaly_score'].mean():.4f}")
        print(f"  - Median: {ml_predictions['anomaly_score'].median():.4f}")
        print(f"  - Std Dev: {ml_predictions['anomaly_score'].std():.4f}")
        print(f"  - Min: {ml_predictions['anomaly_score'].min():.4f}")
        print(f"  - Max: {ml_predictions['anomaly_score'].max():.4f}")
        
      
        print(f"\n" + "=" * 60)
        print("FEATURE IMPORTANCE")
        print("=" * 60)
        
        feature_importance = ml_model.get_feature_importance()
        if feature_importance:
            print("\nTop 10 Most Important Features:")
            print("-" * 40)
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            for i, (feature, importance) in enumerate(sorted_features[:10], 1):
                feature_display = feature.replace('_', ' ').title()
                print(f"{i:2d}. {feature_display:<30} {importance:.4f}")
        else:
            print("Feature importance not available")
        
        
        print(f"\n" + "=" * 60)
        print("ANOMALY ANALYSIS")
        print("=" * 60)
        
        anomalies = ml_predictions[ml_predictions['is_anomaly'] == True]
        normal = ml_predictions[ml_predictions['is_anomaly'] == False]
        
        print(f"Total Providers: {len(ml_predictions)}")
        print(f"Anomalies: {len(anomalies)} ({len(anomalies)/len(ml_predictions)*100:.1f}%)")
        print(f"Normal: {len(normal)} ({len(normal)/len(ml_predictions)*100:.1f}%)")
        
        if len(anomalies) > 0:
            print(f"\nAnomalies Risk Score Range: {anomalies['risk_score'].min():.2f} - {anomalies['risk_score'].max():.2f}")
            print(f"Normal Risk Score Range: {normal['risk_score'].min():.2f} - {normal['risk_score'].max():.2f}")
        
    
        print(f"\n" + "=" * 60)
        print("SAVING RESULTS")
        print("=" * 60)
        
        output_file = "isolation_forest_test_results.csv"
        ml_predictions.to_csv(output_file, index=False)
        print(f" Results saved to: {output_file}")
        
        
        model_file = "isolation_forest_test_model.joblib"
        ml_model.save_model(model_file)
        print(f" Model saved to: {model_file}")
        
        print(f"\n" + "=" * 60)
        print("ISOLATION FOREST TEST COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        
        return ml_predictions
        
    except Exception as e:
        print(f" Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = test_isolation_forest()