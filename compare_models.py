#!/usr/bin/env python3
"""
Drug Diversion Detection - Model Comparison and Experiment Tracking
This script compares different model configurations and tracks performance.
"""

import os
import sys
import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from typing import Dict, List, Any

# Add project root to path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

def load_model_results() -> List[Dict[str, Any]]:
    """Load all model metadata files for comparison."""
    
    results_dir = "results"
    if not os.path.exists(results_dir):
        print("❌ No results directory found. Run train_model.py first.")
        return []
    
    model_results = []
    
    # Find all model metadata files
    for filename in os.listdir(results_dir):
        if filename.startswith("model_metadata_") and filename.endswith(".json"):
            filepath = os.path.join(results_dir, filename)
            
            try:
                with open(filepath, 'r') as f:
                    metadata = json.load(f)
                    model_results.append(metadata)
            except Exception as e:
                print(f"⚠️ Error loading {filename}: {str(e)}")
    
    return model_results

def compare_model_performance(model_results: List[Dict[str, Any]]) -> pd.DataFrame:
    """Create a comparison DataFrame of model performance."""
    
    comparison_data = []
    
    for result in model_results:
        model_data = {
            'Model Name': result['model_name'],
            'Contamination': result['parameters']['contamination'],
            'N Estimators': result['parameters']['n_estimators'],
            'Anomalies Detected': result['performance']['anomalies_detected'],
            'Anomaly Rate (%)': result['performance']['anomaly_rate'],
            'Mean Risk Score': result['performance']['risk_score_stats']['mean'],
            'Max Risk Score': result['performance']['risk_score_stats']['max'],
            'Risk Score Std': result['performance']['risk_score_stats']['std'],
            'Training Samples': result['training_data']['n_samples'],
            'Features Used': result['training_data']['n_features'],
            'Timestamp': result['timestamp']
        }
        comparison_data.append(model_data)
    
    return pd.DataFrame(comparison_data)

def analyze_feature_importance(model_results: List[Dict[str, Any]]) -> Dict[str, pd.DataFrame]:
    """Analyze feature importance across different models."""
    
    feature_importance_data = {}
    
    for result in model_results:
        model_name = result['model_name']
        feature_importance = result.get('feature_importance', {})
        
        if feature_importance:
            # Convert to DataFrame
            importance_df = pd.DataFrame([
                {'Feature': feature, 'Importance': importance}
                for feature, importance in feature_importance.items()
            ]).sort_values('Importance', ascending=False)
            
            feature_importance_data[model_name] = importance_df
    
    return feature_importance_data

def create_performance_visualizations(comparison_df: pd.DataFrame, feature_importance_data: Dict[str, pd.DataFrame]):
    """Create visualizations for model comparison."""
    
    # Create plots directory
    plots_dir = "plots"
    os.makedirs(plots_dir, exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # 1. Anomaly Detection Rate Comparison
    plt.figure(figsize=(10, 6))
    bars = plt.bar(comparison_df['Model Name'], comparison_df['Anomaly Rate (%)'])
    plt.title('Anomaly Detection Rate by Model', fontsize=14, fontweight='bold')
    plt.xlabel('Model Configuration')
    plt.ylabel('Anomaly Rate (%)')
    plt.xticks(rotation=45)
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.1f}%', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(f'{plots_dir}/anomaly_rates.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Risk Score Distribution
    plt.figure(figsize=(12, 6))
    
    # Load prediction data for each model
    for i, (_, row) in enumerate(comparison_df.iterrows()):
        model_name = row['Model Name']
        predictions_file = f"results/predictions_{model_name}.csv"
        
        if os.path.exists(predictions_file):
            predictions = pd.read_csv(predictions_file)
            plt.subplot(1, len(comparison_df), i+1)
            plt.hist(predictions['risk_score'], bins=30, alpha=0.7, edgecolor='black')
            plt.title(f'{model_name.title()} Model')
            plt.xlabel('Risk Score')
            plt.ylabel('Frequency')
    
    plt.suptitle('Risk Score Distributions by Model', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'{plots_dir}/risk_score_distributions.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 3. Feature Importance Comparison (Top 10 features)
    if feature_importance_data:
        fig, axes = plt.subplots(1, len(feature_importance_data), figsize=(15, 6))
        if len(feature_importance_data) == 1:
            axes = [axes]
        
        for i, (model_name, importance_df) in enumerate(feature_importance_data.items()):
            top_features = importance_df.head(10)
            
            axes[i].barh(range(len(top_features)), top_features['Importance'])
            axes[i].set_yticks(range(len(top_features)))
            axes[i].set_yticklabels([f.replace('_', ' ').title() for f in top_features['Feature']])
            axes[i].set_title(f'{model_name.title()} Model')
            axes[i].set_xlabel('Feature Importance')
            axes[i].invert_yaxis()
        
        plt.suptitle('Top 10 Feature Importance by Model', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{plots_dir}/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    print(f"✓ Visualizations saved to {plots_dir}/ directory")

def generate_experiment_report(comparison_df: pd.DataFrame, feature_importance_data: Dict[str, pd.DataFrame]) -> str:
    """Generate a comprehensive experiment report."""
    
    report = []
    report.append("# Drug Diversion Detection - Model Experiment Report")
    report.append(f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    
    # Executive Summary
    report.append("## Executive Summary")
    report.append("")
    report.append(f"This report compares {len(comparison_df)} different Isolation Forest model configurations")
    report.append("for drug diversion detection. The models vary in contamination rates and complexity.")
    report.append("")
    
    # Model Performance Comparison
    report.append("## Model Performance Comparison")
    report.append("")
    
    # Create markdown table
    report.append("| Model | Contamination | Anomalies | Rate | Mean Risk | Max Risk | Std Risk |")
    report.append("|-------|---------------|-----------|------|-----------|----------|----------|")
    
    for _, row in comparison_df.iterrows():
        report.append(f"| {row['Model Name']} | {row['Contamination']:.2f} | {row['Anomalies Detected']} | {row['Anomaly Rate (%)']:.1f}% | {row['Mean Risk Score']:.1f} | {row['Max Risk Score']:.1f} | {row['Risk Score Std']:.1f} |")
    
    report.append("")
    
    # Best Performing Model
    best_model_idx = comparison_df['Anomaly Rate (%)'].idxmax()
    best_model = comparison_df.iloc[best_model_idx]
    
    report.append("## Recommendations")
    report.append("")
    report.append(f"**Best Performing Model: {best_model['Model Name'].title()}**")
    report.append("")
    report.append(f"- Contamination Rate: {best_model['Contamination']:.2f}")
    report.append(f"- Anomalies Detected: {best_model['Anomalies Detected']} ({best_model['Anomaly Rate (%)']:.1f}%)")
    report.append(f"- Mean Risk Score: {best_model['Mean Risk Score']:.1f}")
    report.append("")
    
    # Model Selection Guidance
    report.append("### Model Selection Guidance")
    report.append("")
    report.append("- **Conservative Model**: Use for high-stakes environments where false positives are costly")
    report.append("- **Default Model**: Balanced approach suitable for most healthcare settings")
    report.append("- **Sensitive Model**: Use when you want to catch more potential cases, can handle more false positives")
    report.append("")
    
    # Feature Importance Analysis
    if feature_importance_data:
        report.append("## Feature Importance Analysis")
        report.append("")
        
        for model_name, importance_df in feature_importance_data.items():
            report.append(f"### {model_name.title()} Model - Top 5 Features")
            report.append("")
            
            top_5 = importance_df.head(5)
            for i, (_, row) in enumerate(top_5.iterrows(), 1):
                feature_name = row['Feature'].replace('_', ' ').title()
                importance = row['Importance']
                report.append(f"{i}. **{feature_name}**: {importance:.4f}")
            
            report.append("")
    
    # Technical Details
    report.append("## Technical Details")
    report.append("")
    report.append("### Model Configuration")
    report.append("")
    report.append("- **Algorithm**: Isolation Forest")
    report.append("- **Random State**: 42 (for reproducibility)")
    report.append("- **Feature Engineering**: Normalized features with standard scaling")
    report.append("")
    
    # Data Summary
    if not comparison_df.empty:
        sample_row = comparison_df.iloc[0]
        report.append("### Training Data")
        report.append("")
        report.append(f"- **Training Samples**: {sample_row['Training Samples']:,}")
        report.append(f"- **Features Used**: {sample_row['Features Used']}")
        report.append("")
    
    # Next Steps
    report.append("## Next Steps")
    report.append("")
    report.append("1. **Deploy Selected Model**: Use the recommended model in production")
    report.append("2. **Monitor Performance**: Track false positive/negative rates")
    report.append("3. **Retrain Periodically**: Update model with new data")
    report.append("4. **Validate Results**: Have clinical experts review flagged cases")
    report.append("")
    
    return "\\n".join(report)

def main():
    """Main function to compare models and generate reports."""
    
    print("📊 DRUG DIVERSION DETECTION - MODEL COMPARISON")
    print("=" * 70)
    
    # 1. Load model results
    print("1. Loading model results...")
    model_results = load_model_results()
    
    if not model_results:
        print("❌ No model results found. Please run train_model.py first.")
        return
    
    print(f"   ✓ Found {len(model_results)} trained models")
    
    # 2. Create comparison DataFrame
    print("\\n2. Analyzing model performance...")
    comparison_df = compare_model_performance(model_results)
    
    print("\\n📊 MODEL PERFORMANCE COMPARISON")
    print("-" * 70)
    print(comparison_df.to_string(index=False))
    
    # 3. Analyze feature importance
    print("\\n3. Analyzing feature importance...")
    feature_importance_data = analyze_feature_importance(model_results)
    
    if feature_importance_data:
        print("\\n🔍 TOP 5 MOST IMPORTANT FEATURES BY MODEL")
        print("-" * 70)
        
        for model_name, importance_df in feature_importance_data.items():
            print(f"\\n{model_name.upper()} MODEL:")
            top_5 = importance_df.head(5)
            for i, (_, row) in enumerate(top_5.iterrows(), 1):
                feature_name = row['Feature'].replace('_', ' ').title()
                importance = row['Importance']
                print(f"  {i}. {feature_name:<30} {importance:.4f}")
    
    # 4. Create visualizations
    print("\\n4. Creating visualizations...")
    create_performance_visualizations(comparison_df, feature_importance_data)
    
    # 5. Generate experiment report
    print("\\n5. Generating experiment report...")
    report_content = generate_experiment_report(comparison_df, feature_importance_data)
    
    report_file = "results/experiment_report.md"
    with open(report_file, 'w') as f:
        f.write(report_content)
    
    print(f"   ✓ Report saved to: {report_file}")
    
    # 6. Save comparison data
    comparison_file = "results/model_comparison.csv"
    comparison_df.to_csv(comparison_file, index=False)
    print(f"   ✓ Comparison data saved to: {comparison_file}")
    
    # 7. Recommendations
    print("\\n" + "=" * 70)
    print("🎯 RECOMMENDATIONS")
    print("=" * 70)
    
    if not comparison_df.empty:
        # Find best model by anomaly rate
        best_model_idx = comparison_df['Anomaly Rate (%)'].idxmax()
        best_model = comparison_df.iloc[best_model_idx]
        
        print(f"\\n🏆 RECOMMENDED MODEL: {best_model['Model Name'].upper()}")
        print(f"   • Detects {best_model['Anomalies Detected']} anomalies ({best_model['Anomaly Rate (%)']:.1f}%)")
        print(f"   • Mean risk score: {best_model['Mean Risk Score']:.1f}")
        print(f"   • Contamination rate: {best_model['Contamination']:.2f}")
        
        print(f"\\n📁 FILES CREATED:")
        print(f"   • Model comparison: {comparison_file}")
        print(f"   • Experiment report: {report_file}")
        print(f"   • Visualizations: plots/ directory")
        
        print(f"\\n🚀 NEXT STEPS:")
        print(f"   • Review experiment report: {report_file}")
        print(f"   • Test selected model: python test_model.py --model {best_model['Model Name']}")
        print(f"   • Deploy in pipeline: python main.py")
    
    print("\\n" + "=" * 70)
    print("✅ MODEL COMPARISON COMPLETED!")
    print("=" * 70)

if __name__ == "__main__":
    main()