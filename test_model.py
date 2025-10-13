
"""
Drug Diversion Detection - Model Testing Script
This script loads and tests trained models with new data.
"""

import os
import sys
import pandas as pd
import numpy as np
import argparse
import json
from datetime import datetime


current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.models.isolation_forest import IsolationForestModel
from drug_diversion_detection.config import get_config

def load_trained_model(model_name: str) -> IsolationForestModel:
    
    
    model_file = f"models/isolation_forest_{model_name}.pkl"
    
    if not os.path.exists(model_file):
        available_models = []
        if os.path.exists("models"):
            available_models = [f for f in os.listdir("models") if f.endswith(".pkl")]
        
        raise FileNotFoundError(
            f"Model file not found: {model_file}\\n"
            f"Available models: {available_models}\\n"
            f"Run 'python train_model.py' to train models first."
        )
    
    model = IsolationForestModel()
    model.load_model(model_file)
    
    return model

def test_model_performance(model: IsolationForestModel, model_name: str) -> dict:
    
    
    print(f"\\n TESTING MODEL: {model_name.upper()}")
    print("=" * 50)
    
    try:
        
        print("1. Loading test data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        print(f"   ✓ Loaded {len(data)} tables with {len(controlled_substances)} controlled substances")
        
        
        print("\\n2. Creating feature matrix...")
        config = get_config()
        feature_engineer = FeatureEngineer(config)
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        
        print(f"   ✓ Feature matrix: {len(feature_matrix)} providers × {len(feature_matrix.columns)-1} features")
        
        
        print("\\n3. Generating predictions...")
        predictions = model.predict(normalized_features)
        
        anomaly_count = predictions['is_anomaly'].sum()
        anomaly_rate = anomaly_count / len(predictions) * 100
        
        print(f"   ✓ Predictions generated for {len(predictions)} providers")
        print(f"   ✓ Anomalies detected: {anomaly_count} ({anomaly_rate:.1f}%)")
        
        
        print("\\n4. Analyzing results...")
        
        risk_stats = {
            'min': float(predictions['risk_score'].min()),
            'max': float(predictions['risk_score'].max()),
            'mean': float(predictions['risk_score'].mean()),
            'median': float(predictions['risk_score'].median()),
            'std': float(predictions['risk_score'].std())
        }
        
        print(f"   ✓ Risk score statistics calculated")
        
        
        print("\\n TOP 10 HIGHEST RISK PROVIDERS")
        print("-" * 50)
        
        top_providers = predictions.nlargest(10, 'risk_score')
        
        print(f"{'Rank':<4} {'Provider ID':<12} {'Risk Score':<12} {'Anomaly':<8}")
        print("-" * 50)
        
        for i, (_, row) in enumerate(top_providers.iterrows(), 1):
            is_anomaly = "YES" if row['is_anomaly'] else "NO"
            print(f"{i:<4} {row['provider_id']:<12} {row['risk_score']:<12.2f} {is_anomaly:<8}")
        
        
        print("\\n RISK SCORE DISTRIBUTION")
        print("-" * 30)
        
        
        bins = [0, 20, 40, 60, 80, 100]
        labels = ['Very Low', 'Low', 'Medium', 'High', 'Very High']
        predictions['risk_category'] = pd.cut(predictions['risk_score'], bins=bins, labels=labels, include_lowest=True)
        
        risk_distribution = predictions['risk_category'].value_counts().sort_index()
        
        for category, count in risk_distribution.items():
            percentage = count / len(predictions) * 100
            print(f"  {category:<10}: {count:>3} providers ({percentage:>5.1f}%)")
        
        
        print("\\n TOP 10 FEATURE IMPORTANCE")
        print("-" * 40)
        
        feature_importance = model.get_feature_importance()
        if feature_importance:
            sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
            
            for i, (feature, importance) in enumerate(sorted_features[:10], 1):
                feature_display = feature.replace('_', ' ').title()
                print(f"{i:2d}. {feature_display:<30} {importance:.4f}")
        
        
        print("\\n SAVING TEST RESULTS")
        print("-" * 25)
        
        
        test_results_file = f"results/test_results_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        predictions.to_csv(test_results_file, index=False)
        print(f"   ✓ Test predictions: {test_results_file}")
        
        
        test_summary = {
            'model_name': model_name,
            'test_timestamp': datetime.now().isoformat(),
            'test_data': {
                'n_providers': len(predictions),
                'n_features': len(feature_matrix.columns) - 1
            },
            'results': {
                'anomalies_detected': int(anomaly_count),
                'anomaly_rate': float(anomaly_rate),
                'risk_score_stats': risk_stats,
                'risk_distribution': risk_distribution.to_dict()
            },
            'top_risk_providers': top_providers[['provider_id', 'risk_score', 'is_anomaly']].to_dict('records'),
            'files': {
                'predictions': test_results_file
            }
        }
        
        summary_file = f"results/test_summary_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(summary_file, 'w') as f:
            json.dump(test_summary, f, indent=2)
        print(f"   ✓ Test summary: {summary_file}")
        
        return test_summary
        
    except Exception as e:
        print(f" Error during model testing: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

def compare_with_patterns(model_predictions: pd.DataFrame) -> dict:
    
    
    print("\\n COMPARING WITH PATTERN-BASED DETECTION")
    print("=" * 50)
    
    comparison_results = {}
    
    # Check if pattern results exist
    pattern_files = {
        'high_volume': 'results/high_volume_detection_results.csv',
        'late_night': 'results/late_night_detection_results.csv',
        'excessive_waste': 'results/excessive_waste_detection_results.csv'
    }
    
    for pattern_name, pattern_file in pattern_files.items():
        if os.path.exists(pattern_file):
            try:
                pattern_results = pd.read_csv(pattern_file)
                
                # Find common providers
                common_providers = set(model_predictions['provider_id']).intersection(
                    set(pattern_results['provider_id'])
                )
                
                if common_providers:
                    
                    flag_column = f"{pattern_name}_flag"
                    if flag_column in pattern_results.columns:
                        pattern_flagged = set(
                            pattern_results[pattern_results[flag_column] == 1]['provider_id']
                        )
                        
                        
                        model_flagged = set(
                            model_predictions[model_predictions['is_anomaly'] == True]['provider_id']
                        )
                        
                        
                        overlap = pattern_flagged.intersection(model_flagged)
                        
                        comparison_results[pattern_name] = {
                            'pattern_flagged': len(pattern_flagged),
                            'model_flagged': len(model_flagged),
                            'overlap': len(overlap),
                            'overlap_rate': len(overlap) / max(len(pattern_flagged), 1) * 100
                        }
                        
                        print(f"\\n{pattern_name.upper()} PATTERN:")
                        print(f"  Pattern flagged: {len(pattern_flagged)} providers")
                        print(f"  Model flagged: {len(model_flagged)} providers")
                        print(f"  Overlap: {len(overlap)} providers ({len(overlap) / max(len(pattern_flagged), 1) * 100:.1f}%)")
                
            except Exception as e:
                print(f" Error comparing with {pattern_name}: {str(e)}")
    
    return comparison_results

def main():
    
    
    parser = argparse.ArgumentParser(description='Test trained drug diversion detection models')
    parser.add_argument('--model', type=str, default='default', 
                       help='Model name to test (default, conservative, sensitive)')
    parser.add_argument('--compare-patterns', action='store_true',
                       help='Compare results with pattern-based detection')
    
    args = parser.parse_args()
    
    print(" DRUG DIVERSION DETECTION - MODEL TESTING")
    print("=" * 70)
    
    try:
        
        print(f"Loading trained model: {args.model}")
        model = load_trained_model(args.model)
        
        model_info = model.get_model_info()
        print(f"   ✓ Model loaded successfully")
        print(f"   ✓ Features: {model_info['n_features']}")
        print(f"   ✓ Trained: {model_info['is_trained']}")
        
        
        test_results = test_model_performance(model, args.model)
        
        if not test_results:
            print(" Model testing failed")
            return
        
        
        if args.compare_patterns:
            
            latest_predictions_file = f"results/test_results_{args.model}_{datetime.now().strftime('%Y%m%d')}"
            
            
            results_dir = "results"
            test_files = [f for f in os.listdir(results_dir) if f.startswith(f"test_results_{args.model}_")]
            
            if test_files:
                latest_file = sorted(test_files)[-1]  
                predictions_df = pd.read_csv(os.path.join(results_dir, latest_file))
                
                comparison_results = compare_with_patterns(predictions_df)
                
                
                test_results['pattern_comparison'] = comparison_results
        
        
        print("\\n" + "=" * 70)
        print(f" MODEL TESTING COMPLETED: {args.model.upper()}")
        print("=" * 70)
        
        print(f"\\nTest Results:")
        print(f"  • Providers analyzed: {test_results['test_data']['n_providers']}")
        print(f"  • Anomalies detected: {test_results['results']['anomalies_detected']}")
        print(f"  • Detection rate: {test_results['results']['anomaly_rate']:.1f}%")
        print(f"  • Mean risk score: {test_results['results']['risk_score_stats']['mean']:.1f}")
        
        print(f"\\nFiles created:")
        print(f"  • Predictions: {test_results['files']['predictions']}")
        
        print(f"\\nNext steps:")
        print(f"  • Review high-risk providers in the results file")
        print(f"  • Compare with other models: python test_model.py --model <other_model>")
        print(f"  • Use in production: python main.py --model {args.model}")
        
    except Exception as e:
        print(f" Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()