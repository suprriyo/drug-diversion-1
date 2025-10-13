"""
Versioned Drug Diversion Detection Pipeline

This script runs the detection pipeline and automatically creates
a new version for tracking and comparison purposes.
"""

import pandas as pd
import numpy as np
import sys
import os
from datetime import datetime

# Add the project directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.models import IsolationForestModel
from drug_diversion_detection.scoring import RiskScorer
from drug_diversion_detection.config import get_config
from drug_diversion_detection.versioning import ModelVersionManager


def run_versioned_detection(description: str = "", tags: list = None, config_overrides: dict = None):
    """
    Run detection pipeline with automatic version tracking.
    
    Args:
        description: Description of this run (e.g., "Increased sensitivity", "Production config")
        tags: Tags for categorizing this version (e.g., ['high-sensitivity', 'test'])
        config_overrides: Dictionary of configuration overrides
    """
    
    print("=" * 70)
    print("🔄 VERSIONED DRUG DIVERSION DETECTION PIPELINE")
    print("=" * 70)
    
    # Initialize version manager
    version_manager = ModelVersionManager()
    
    # Get base configuration
    config = get_config()
    
    # Apply any overrides
    if config_overrides:
        print(f"📝 Applying configuration overrides:")
        for key, value in config_overrides.items():
            if '.' in key:  # Nested config like 'model_params.contamination'
                parts = key.split('.')
                config_section = config
                for part in parts[:-1]:
                    if part not in config_section:
                        config_section[part] = {}
                    config_section = config_section[part]
                config_section[parts[-1]] = value
                print(f"  - {key}: {value}")
            else:
                config[key] = value
                print(f"  - {key}: {value}")
    
    try:
        # 1. Load data
        print("\n1️⃣ Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        print(f"   ✓ Loaded {len(data)} data tables with {len(controlled_substances)} controlled substances")
        
        # 2. Feature engineering
        print("\n2️⃣ Running feature engineering...")
        feature_engineer = FeatureEngineer(config)
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        print(f"   ✓ Created feature matrix: {len(feature_matrix)} providers × {len(feature_matrix.columns)-1} features")
        
        # 3. Train ML model
        print("\n3️⃣ Training ML model...")
        ml_model = IsolationForestModel(config)
        training_results = ml_model.train(normalized_features)
        print(f"   ✓ Model trained: {training_results['n_samples']} samples, contamination={ml_model.contamination}")
        
        # 4. Generate predictions
        print("\n4️⃣ Generating predictions...")
        ml_predictions = ml_model.predict(normalized_features)
        anomaly_count = ml_predictions['is_anomaly'].sum()
        print(f"   ✓ Predictions: {anomaly_count} anomalies ({anomaly_count/len(ml_predictions)*100:.1f}%)")
        
        # 5. Calculate risk scores
        print("\n5️⃣ Calculating risk scores...")
        risk_scorer = RiskScorer(config)
        feature_importance = ml_model.get_feature_importance()
        risk_results = risk_scorer.calculate_risk_scores(ml_predictions, feature_matrix, feature_importance)
        
        risk_summary = risk_scorer.get_risk_summary()
        print(f"   ✓ Risk scoring: {risk_summary['high_risk_providers']} high-risk providers identified")
        
        # 6. Create version
        print("\n6️⃣ Creating version...")
        version_id = version_manager.create_version(
            config=config,
            results_df=risk_results,
            feature_importance=feature_importance,
            description=description,
            tags=tags or []
        )
        print(f"   ✓ Version created: {version_id}")
        
        # 7. Display results summary
        print(f"\n" + "=" * 70)
        print(f"📊 VERSION {version_id} RESULTS SUMMARY")
        print("=" * 70)
        
        print(f"Description: {description}")
        print(f"Tags: {', '.join(tags or [])}")
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        print(f"\n🎯 Key Metrics:")
        print(f"  - Total Providers: {len(risk_results)}")
        print(f"  - High Risk: {risk_summary['high_risk_providers']} ({risk_summary['high_risk_providers']/len(risk_results)*100:.1f}%)")
        print(f"  - Medium Risk: {risk_summary['risk_level_distribution'].get('Medium', 0)} ({risk_summary['risk_level_distribution'].get('Medium', 0)/len(risk_results)*100:.1f}%)")
        print(f"  - ML Anomalies: {anomaly_count} ({anomaly_count/len(risk_results)*100:.1f}%)")
        print(f"  - Mean Risk Score: {risk_results['combined_risk_score'].mean():.2f}")
        print(f"  - Max Risk Score: {risk_results['combined_risk_score'].max():.2f}")
        
        print(f"\n🔝 Top 5 Highest Risk Providers:")
        top_5 = risk_results.nlargest(5, 'combined_risk_score')
        for i, (_, row) in enumerate(top_5.iterrows(), 1):
            print(f"  {i}. Provider {row['provider_id']}: {row['combined_risk_score']:.1f} ({row['risk_level']})")
        
        # 8. Show version comparison if there are previous versions
        print(f"\n📈 VERSION COMPARISON:")
        all_versions = version_manager.list_versions()
        if len(all_versions) > 1:
            # Compare with the previous version
            latest_versions = all_versions.head(2)['version_id'].tolist()
            comparison = version_manager.compare_versions(latest_versions)
            
            print("Comparison with previous version:")
            print(comparison[['version_id', 'high_risk_count', 'high_risk_pct', 'anomaly_rate', 'mean_risk_score']].to_string(index=False))
        else:
            print("This is the first version - no comparison available")
        
        print(f"\n✅ Pipeline completed successfully!")
        print(f"Version {version_id} saved and ready for analysis.")
        
        return version_id, risk_results
        
    except Exception as e:
        print(f"❌ Pipeline failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None


def main():
    """Interactive main function for running versioned detection."""
    
    print("🏥 Versioned Drug Diversion Detection")
    print("Choose a configuration preset or create custom:")
    print()
    print("1. Standard Configuration")
    print("2. High Sensitivity (Minimize False Negatives)")
    print("3. Conservative (Minimize False Positives)")
    print("4. Custom Configuration")
    print("5. View Previous Versions")
    print("6. Compare Versions")
    print("0. Exit")
    
    choice = input("\nEnter your choice (0-6): ").strip()
    
    if choice == "1":
        # Standard configuration
        description = "Standard detection configuration"
        tags = ["standard", "baseline"]
        config_overrides = {}
        
    elif choice == "2":
        # High sensitivity
        description = "High sensitivity - minimize false negatives"
        tags = ["high-sensitivity", "comprehensive"]
        config_overrides = {
            'model_params.contamination': 0.15,
            'risk_scoring.model_weight': 0.3,
            'risk_scoring.pattern_weight': 0.7,
            'risk_scoring.high_risk_percentile': 85
        }
        
    elif choice == "3":
        # Conservative
        description = "Conservative - minimize false positives"
        tags = ["conservative", "precise"]
        config_overrides = {
            'model_params.contamination': 0.03,
            'risk_scoring.model_weight': 0.8,
            'risk_scoring.pattern_weight': 0.2,
            'risk_scoring.high_risk_percentile': 97
        }
        
    elif choice == "4":
        # Custom configuration
        description = input("Enter description for this run: ")
        tags_input = input("Enter tags (comma-separated, optional): ")
        tags = [tag.strip() for tag in tags_input.split(",")] if tags_input else []
        
        print("\nCustom configuration options:")
        contamination = input("ML contamination rate (0.05 = 5%, default 0.05): ") or "0.05"
        model_weight = input("Model weight in scoring (0.6 = 60%, default 0.6): ") or "0.6"
        pattern_weight = input("Pattern weight in scoring (0.4 = 40%, default 0.4): ") or "0.4"
        
        config_overrides = {
            'model_params.contamination': float(contamination),
            'risk_scoring.model_weight': float(model_weight),
            'risk_scoring.pattern_weight': float(pattern_weight)
        }
        
    elif choice == "5":
        # View previous versions
        manager = ModelVersionManager()
        versions = manager.list_versions()
        if versions.empty:
            print("No previous versions found.")
        else:
            print("\nPrevious Versions:")
            print(versions.to_string(index=False))
        return
        
    elif choice == "6":
        # Compare versions
        manager = ModelVersionManager()
        versions = manager.list_versions()
        if len(versions) < 2:
            print("Need at least 2 versions to compare.")
            return
        
        print("\nAvailable versions:")
        print(versions[['version_id', 'timestamp', 'description']].to_string(index=False))
        
        version_ids = input("\nEnter version IDs to compare (comma-separated): ").split(",")
        version_ids = [v.strip() for v in version_ids]
        
        comparison = manager.compare_versions(version_ids)
        print("\nVersion Comparison:")
        print(comparison.to_string(index=False))
        return
        
    elif choice == "0":
        print("Goodbye!")
        return
        
    else:
        print("Invalid choice.")
        return
    
    # Run the detection pipeline
    version_id, results = run_versioned_detection(description, tags, config_overrides)
    
    if version_id:
        print(f"\n🎉 Success! Version {version_id} created.")
        
        # Ask if user wants to view detailed results
        view_details = input("\nView detailed results? (y/n): ").lower().startswith('y')
        if view_details and results is not None:
            print("\nTop 10 Highest Risk Providers:")
            top_10 = results.nlargest(10, 'combined_risk_score')
            display_cols = ['provider_id', 'combined_risk_score', 'risk_level', 'pattern_count']
            print(top_10[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()