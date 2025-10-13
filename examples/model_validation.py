"""
Isolation Forest Model Validation & Credibility Assessment

This script provides comprehensive validation methods to assess
the credibility and performance of the Isolation Forest model.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sys
import os
from scipy import stats
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Add the project directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.models import IsolationForestModel
from drug_diversion_detection.config import get_config


def validate_isolation_forest():
    """Comprehensive validation of Isolation Forest model."""
    
    print("=" * 80)
    print("🔍 ISOLATION FOREST MODEL VALIDATION & CREDIBILITY ASSESSMENT")
    print("=" * 80)
    
    # Load data and train model
    print("\n📊 Loading data and training model...")
    data_loader = DataLoader("output")
    data = data_loader.load_data()
    controlled_substances = data_loader.get_controlled_substances()
    
    config = get_config()
    feature_engineer = FeatureEngineer(config)
    feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
    normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
    
    # Train model
    model = IsolationForestModel(config)
    training_results = model.train(normalized_features)
    predictions = model.predict(normalized_features)
    
    print(f"✓ Model trained on {len(normalized_features)} providers with {len(normalized_features.columns)-1} features")
    
    # 1. STATISTICAL VALIDATION
    print(f"\n" + "=" * 80)
    print("1️⃣ STATISTICAL VALIDATION")
    print("=" * 80)
    
    # 1.1 Score Distribution Analysis
    print("\n📈 Score Distribution Analysis:")
    anomaly_scores = predictions['anomaly_score']
    risk_scores = predictions['risk_score']
    
    print(f"Anomaly Score Statistics:")
    print(f"  Mean: {anomaly_scores.mean():.4f}")
    print(f"  Std:  {anomaly_scores.std():.4f}")
    print(f"  Min:  {anomaly_scores.min():.4f}")
    print(f"  Max:  {anomaly_scores.max():.4f}")
    
    # Check for normal distribution (should be roughly normal for good model)
    shapiro_stat, shapiro_p = stats.shapiro(anomaly_scores.sample(min(5000, len(anomaly_scores))))
    print(f"  Normality test (Shapiro-Wilk): p-value = {shapiro_p:.4f}")
    if shapiro_p > 0.05:
        print("  ✓ Scores appear normally distributed (good sign)")
    else:
        print("  ⚠️ Scores may not be normally distributed")
    
    # 1.2 Contamination Rate Validation
    print(f"\n🎯 Contamination Rate Validation:")
    expected_anomalies = int(len(predictions) * model.contamination)
    actual_anomalies = predictions['is_anomaly'].sum()
    
    print(f"  Expected anomalies: {expected_anomalies}")
    print(f"  Actual anomalies: {actual_anomalies}")
    print(f"  Difference: {abs(expected_anomalies - actual_anomalies)}")
    
    if abs(expected_anomalies - actual_anomalies) <= 2:
        print("  ✓ Contamination rate is accurate")
    else:
        print("  ⚠️ Contamination rate deviation detected")
    
    # 2. FEATURE IMPORTANCE VALIDATION
    print(f"\n" + "=" * 80)
    print("2️⃣ FEATURE IMPORTANCE VALIDATION")
    print("=" * 80)
    
    feature_importance = model.get_feature_importance()
    if feature_importance:
        print("\n🔝 Top 10 Most Important Features:")
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        
        for i, (feature, importance) in enumerate(sorted_features[:10], 1):
            feature_display = feature.replace('_', ' ').title()
            print(f"  {i:2d}. {feature_display:<40} {importance:.4f}")
        
        # Validate feature importance makes clinical sense
        high_importance_features = [f for f, imp in sorted_features[:5]]
        clinical_features = ['high_volume', 'late_night', 'excessive_waste', 'cancelled_order']
        
        clinical_in_top = sum(1 for cf in clinical_features if any(cf in hf for hf in high_importance_features))
        print(f"\n🏥 Clinical Relevance Check:")
        print(f"  Clinically relevant features in top 5: {clinical_in_top}/4")
        
        if clinical_in_top >= 2:
            print("  ✓ Model focuses on clinically relevant features")
        else:
            print("  ⚠️ Model may not be focusing on clinically relevant features")
    
    # 3. ANOMALY QUALITY ASSESSMENT
    print(f"\n" + "=" * 80)
    print("3️⃣ ANOMALY QUALITY ASSESSMENT")
    print("=" * 80)
    
    # 3.1 Silhouette Analysis
    print("\n🎭 Silhouette Analysis (Cluster Quality):")
    
    # Prepare data for silhouette analysis
    X = normalized_features.drop('provider_id', axis=1).fillna(0)
    labels = predictions['is_anomaly'].astype(int)
    
    if len(np.unique(labels)) > 1:
        silhouette_avg = silhouette_score(X, labels)
        print(f"  Average silhouette score: {silhouette_avg:.4f}")
        
        if silhouette_avg > 0.3:
            print("  ✓ Good separation between normal and anomalous providers")
        elif silhouette_avg > 0.1:
            print("  ⚠️ Moderate separation between normal and anomalous providers")
        else:
            print("  ❌ Poor separation between normal and anomalous providers")
    
    # 3.2 Anomaly Score Separation
    print(f"\n📊 Anomaly Score Separation:")
    normal_scores = predictions[predictions['is_anomaly'] == False]['risk_score']
    anomaly_scores_subset = predictions[predictions['is_anomaly'] == True]['risk_score']
    
    if len(anomaly_scores_subset) > 0 and len(normal_scores) > 0:
        # Statistical test for separation
        t_stat, t_p = stats.ttest_ind(anomaly_scores_subset, normal_scores)
        
        print(f"  Normal providers - Mean risk score: {normal_scores.mean():.2f}")
        print(f"  Anomalous providers - Mean risk score: {anomaly_scores_subset.mean():.2f}")
        print(f"  T-test p-value: {t_p:.6f}")
        
        if t_p < 0.001:
            print("  ✓ Highly significant separation between groups")
        elif t_p < 0.05:
            print("  ✓ Significant separation between groups")
        else:
            print("  ⚠️ No significant separation between groups")
    
    # 4. BUSINESS LOGIC VALIDATION
    print(f"\n" + "=" * 80)
    print("4️⃣ BUSINESS LOGIC VALIDATION")
    print("=" * 80)
    
    # 4.1 Pattern Consistency Check
    print("\n🔍 Pattern Consistency Check:")
    
    # Merge with original feature matrix to get pattern flags
    full_results = predictions.merge(feature_matrix, on='provider_id', how='left')
    
    # Check if high-risk providers have more patterns
    flag_columns = [col for col in full_results.columns if col.endswith('_flag')]
    if flag_columns:
        full_results['total_patterns'] = full_results[flag_columns].sum(axis=1)
        
        high_risk_patterns = full_results[full_results['is_anomaly'] == True]['total_patterns'].mean()
        normal_patterns = full_results[full_results['is_anomaly'] == False]['total_patterns'].mean()
        
        print(f"  Average patterns - Anomalous providers: {high_risk_patterns:.2f}")
        print(f"  Average patterns - Normal providers: {normal_patterns:.2f}")
        
        if high_risk_patterns > normal_patterns * 1.5:
            print("  ✓ Anomalous providers have significantly more suspicious patterns")
        elif high_risk_patterns > normal_patterns:
            print("  ⚠️ Anomalous providers have more patterns, but difference is small")
        else:
            print("  ❌ Anomalous providers don't have more suspicious patterns")
    
    # 4.2 Volume Analysis
    print(f"\n📈 Volume Analysis:")
    
    # Check if high-risk providers have higher activity volumes
    volume_features = [col for col in full_results.columns if 'count' in col.lower() or 'admin' in col.lower()]
    
    if volume_features:
        # Calculate average activity for each group
        anomaly_activity = full_results[full_results['is_anomaly'] == True][volume_features].mean().mean()
        normal_activity = full_results[full_results['is_anomaly'] == False][volume_features].mean().mean()
        
        print(f"  Average activity - Anomalous providers: {anomaly_activity:.2f}")
        print(f"  Average activity - Normal providers: {normal_activity:.2f}")
        
        if anomaly_activity > normal_activity * 1.2:
            print("  ✓ Anomalous providers have higher activity levels")
        else:
            print("  ⚠️ Activity levels similar between groups")
    
    # 5. STABILITY VALIDATION
    print(f"\n" + "=" * 80)
    print("5️⃣ STABILITY VALIDATION")
    print("=" * 80)
    
    print("\n🔄 Model Stability Test (Multiple Random Seeds):")
    
    stability_scores = []
    base_anomalies = set(predictions[predictions['is_anomaly'] == True]['provider_id'])
    
    for seed in [42, 123, 456, 789, 999]:
        # Train model with different random seed
        test_config = config.copy()
        test_config['model_params'] = test_config.get('model_params', {}).copy()
        test_config['model_params']['random_state'] = seed
        
        test_model = IsolationForestModel(test_config)
        test_model.train(normalized_features)
        test_predictions = test_model.predict(normalized_features)
        
        test_anomalies = set(test_predictions[test_predictions['is_anomaly'] == True]['provider_id'])
        
        # Calculate overlap with base model
        overlap = len(base_anomalies.intersection(test_anomalies))
        stability = overlap / len(base_anomalies) if base_anomalies else 0
        stability_scores.append(stability)
    
    avg_stability = np.mean(stability_scores)
    print(f"  Average stability across 5 random seeds: {avg_stability:.3f}")
    
    if avg_stability > 0.8:
        print("  ✓ Model is highly stable")
    elif avg_stability > 0.6:
        print("  ⚠️ Model has moderate stability")
    else:
        print("  ❌ Model is unstable - results vary significantly")
    
    # 6. OVERALL CREDIBILITY ASSESSMENT
    print(f"\n" + "=" * 80)
    print("6️⃣ OVERALL CREDIBILITY ASSESSMENT")
    print("=" * 80)
    
    # Calculate credibility score
    credibility_factors = []
    
    # Factor 1: Statistical validity
    if shapiro_p > 0.05:
        credibility_factors.append(("Normal score distribution", 1.0))
    else:
        credibility_factors.append(("Score distribution", 0.5))
    
    # Factor 2: Feature importance
    if clinical_in_top >= 2:
        credibility_factors.append(("Clinical relevance", 1.0))
    else:
        credibility_factors.append(("Clinical relevance", 0.3))
    
    # Factor 3: Separation quality
    if 'silhouette_avg' in locals() and silhouette_avg > 0.3:
        credibility_factors.append(("Cluster separation", 1.0))
    elif 'silhouette_avg' in locals() and silhouette_avg > 0.1:
        credibility_factors.append(("Cluster separation", 0.7))
    else:
        credibility_factors.append(("Cluster separation", 0.3))
    
    # Factor 4: Business logic
    if 'high_risk_patterns' in locals() and high_risk_patterns > normal_patterns * 1.5:
        credibility_factors.append(("Pattern consistency", 1.0))
    else:
        credibility_factors.append(("Pattern consistency", 0.5))
    
    # Factor 5: Stability
    if avg_stability > 0.8:
        credibility_factors.append(("Model stability", 1.0))
    elif avg_stability > 0.6:
        credibility_factors.append(("Model stability", 0.7))
    else:
        credibility_factors.append(("Model stability", 0.3))
    
    # Calculate overall credibility
    total_score = sum(score for _, score in credibility_factors)
    max_score = len(credibility_factors)
    credibility_percentage = (total_score / max_score) * 100
    
    print(f"\n📊 Credibility Assessment:")
    for factor, score in credibility_factors:
        status = "✓" if score >= 0.8 else "⚠️" if score >= 0.5 else "❌"
        print(f"  {status} {factor:<25} {score:.1f}/1.0")
    
    print(f"\n🎯 Overall Credibility Score: {credibility_percentage:.1f}%")
    
    if credibility_percentage >= 80:
        print("  ✅ HIGH CREDIBILITY - Model is reliable for production use")
    elif credibility_percentage >= 60:
        print("  ⚠️ MODERATE CREDIBILITY - Model needs improvement but usable with caution")
    else:
        print("  ❌ LOW CREDIBILITY - Model needs significant improvement")
    
    # 7. RECOMMENDATIONS
    print(f"\n" + "=" * 80)
    print("7️⃣ RECOMMENDATIONS")
    print("=" * 80)
    
    print(f"\n💡 Recommendations for improving model credibility:")
    
    if credibility_percentage < 80:
        print("  🔧 Technical Improvements:")
        if avg_stability < 0.8:
            print("    - Increase n_estimators for better stability")
        if 'silhouette_avg' in locals() and silhouette_avg < 0.3:
            print("    - Review feature engineering - may need better features")
        if clinical_in_top < 2:
            print("    - Adjust feature weights to emphasize clinical patterns")
    
    print("  📋 Validation Steps:")
    print("    - Have domain experts review top 20 flagged providers")
    print("    - Compare results with any known diversion cases")
    print("    - Monitor false positive rates in practice")
    print("    - Collect feedback from compliance teams")
    
    print("  📈 Continuous Improvement:")
    print("    - Retrain model monthly with new data")
    print("    - Track model performance over time")
    print("    - Adjust thresholds based on operational feedback")
    
    # Save validation report
    report_file = "results/model_validation_report.txt"
    os.makedirs("results", exist_ok=True)
    
    with open(report_file, 'w') as f:
        f.write("ISOLATION FOREST MODEL VALIDATION REPORT\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Generated: {pd.Timestamp.now()}\n\n")
        f.write(f"Overall Credibility Score: {credibility_percentage:.1f}%\n\n")
        
        f.write("Credibility Factors:\n")
        for factor, score in credibility_factors:
            f.write(f"  {factor}: {score:.1f}/1.0\n")
        
        f.write(f"\nModel Statistics:\n")
        f.write(f"  Providers analyzed: {len(predictions)}\n")
        f.write(f"  Anomalies detected: {predictions['is_anomaly'].sum()}\n")
        f.write(f"  Average stability: {avg_stability:.3f}\n")
        
        if 'silhouette_avg' in locals():
            f.write(f"  Silhouette score: {silhouette_avg:.4f}\n")
    
    print(f"\n✓ Validation report saved to: {report_file}")
    
    return credibility_percentage, credibility_factors


if __name__ == "__main__":
    try:
        credibility_score, factors = validate_isolation_forest()
        print(f"\nFinal Credibility Score: {credibility_score:.1f}%")
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()