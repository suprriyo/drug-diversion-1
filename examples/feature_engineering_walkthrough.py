"""
Feature Engineering Step-by-Step Walkthrough

This script demonstrates each step of the feature engineering process
in detail, showing how raw healthcare data becomes ML-ready features.
"""

import pandas as pd
import numpy as np
import sys
import os

# Add the project directory to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.config import get_config


def step_by_step_feature_engineering():
    """Walk through feature engineering step by step."""
    
    print("=" * 80)
    print("🔧 FEATURE ENGINEERING STEP-BY-STEP WALKTHROUGH")
    print("=" * 80)
    
    # Step 1: Load Raw Data
    print("\n📊 STEP 1: LOADING RAW HEALTHCARE DATA")
    print("-" * 50)
    
    data_loader = DataLoader("output")
    data = data_loader.load_data()
    controlled_substances = data_loader.get_controlled_substances()
    
    print(f"✓ Loaded {len(data)} healthcare data tables:")
    for table_name, df in data.items():
        print(f"  - {table_name}: {len(df):,} records × {len(df.columns)} columns")
    
    print(f"✓ Identified {len(controlled_substances)} controlled substances")
    
    # Step 2: Initialize Feature Engineer
    print(f"\n🏗️ STEP 2: INITIALIZING FEATURE ENGINEER")
    print("-" * 50)
    
    config = get_config()
    feature_engineer = FeatureEngineer(config)
    
    print("✓ Feature Engineer initialized with pattern detectors:")
    for pattern_name in feature_engineer.pattern_detectors.keys():
        print(f"  - {pattern_name.replace('_', ' ').title()}")
    
    # Step 3: Run Individual Pattern Detectors
    print(f"\n🔍 STEP 3: RUNNING PATTERN DETECTORS")
    print("-" * 50)
    
    pattern_results = feature_engineer._run_pattern_detectors(data, controlled_substances)
    
    print(f"✓ Pattern detection completed. Results:")
    for pattern_name, result_df in pattern_results.items():
        if not result_df.empty:
            flagged_count = result_df.get(f'{pattern_name}_flag', pd.Series([0])).sum()
            print(f"  - {pattern_name}: {len(result_df)} providers, {flagged_count} flagged")
            
            # Show sample columns
            sample_cols = [col for col in result_df.columns if col != 'provider_id'][:3]
            if sample_cols:
                print(f"    Sample features: {', '.join(sample_cols)}")
    
    # Step 4: Aggregate Results
    print(f"\n🔗 STEP 4: AGGREGATING PATTERN RESULTS")
    print("-" * 50)
    
    feature_matrix = feature_engineer._aggregate_pattern_results(pattern_results)
    
    print(f"✓ Aggregated feature matrix created:")
    print(f"  - Providers: {len(feature_matrix)}")
    print(f"  - Features: {len(feature_matrix.columns) - 1}")  # -1 for provider_id
    
    # Show feature categories
    feature_cols = [col for col in feature_matrix.columns if col != 'provider_id']
    flag_features = [col for col in feature_cols if col.endswith('_flag')]
    count_features = [col for col in feature_cols if 'count' in col.lower()]
    rate_features = [col for col in feature_cols if any(x in col.lower() for x in ['rate', 'pct', 'ratio'])]
    
    print(f"  - Flag features: {len(flag_features)}")
    print(f"  - Count features: {len(count_features)}")
    print(f"  - Rate/Percentage features: {len(rate_features)}")
    
    # Step 5: Add Derived Features
    print(f"\n➕ STEP 5: ADDING DERIVED FEATURES")
    print("-" * 50)
    
    feature_matrix_with_derived = feature_engineer._add_derived_features(feature_matrix)
    
    new_features = set(feature_matrix_with_derived.columns) - set(feature_matrix.columns)
    print(f"✓ Added {len(new_features)} derived features:")
    for feature in sorted(new_features):
        print(f"  - {feature}")
    
    # Step 6: Handle Missing Values
    print(f"\n🔧 STEP 6: HANDLING MISSING VALUES")
    print("-" * 50)
    
    # Check missing values before
    missing_before = feature_matrix_with_derived.isnull().sum().sum()
    print(f"Missing values before handling: {missing_before}")
    
    feature_matrix_clean = feature_engineer._handle_missing_values(feature_matrix_with_derived)
    
    missing_after = feature_matrix_clean.isnull().sum().sum()
    print(f"Missing values after handling: {missing_after}")
    print("✓ Missing value handling strategy:")
    print("  - Flag columns: Fill with 0 (not flagged)")
    print("  - Count columns: Fill with 0 (no activity)")
    print("  - Rate/Percentage: Fill with 0 (no percentage)")
    print("  - Other numeric: Fill with median")
    
    # Step 7: Feature Normalization
    print(f"\n📏 STEP 7: FEATURE NORMALIZATION")
    print("-" * 50)
    
    normalized_features = feature_engineer.normalize_features(feature_matrix_clean, fit_scaler=True)
    
    print("✓ Applied RobustScaler normalization:")
    print("  - Preserves flag columns (0/1 values)")
    print("  - Normalizes continuous features to reduce outlier impact")
    print("  - Uses median and IQR for robust scaling")
    
    # Show before/after statistics for a sample feature
    sample_feature = None
    for col in feature_matrix_clean.columns:
        if col != 'provider_id' and not col.endswith('_flag') and feature_matrix_clean[col].std() > 0:
            sample_feature = col
            break
    
    if sample_feature:
        original_stats = feature_matrix_clean[sample_feature].describe()
        normalized_stats = normalized_features[sample_feature].describe()
        
        print(f"\n  Example: {sample_feature}")
        print(f"    Original - Mean: {original_stats['mean']:.2f}, Std: {original_stats['std']:.2f}")
        print(f"    Normalized - Mean: {normalized_stats['mean']:.2f}, Std: {normalized_stats['std']:.2f}")
    
    # Step 8: Final Feature Matrix Analysis
    print(f"\n📈 STEP 8: FINAL FEATURE MATRIX ANALYSIS")
    print("-" * 50)
    
    print(f"✓ Final feature matrix ready for ML:")
    print(f"  - Shape: {normalized_features.shape}")
    print(f"  - Providers: {len(normalized_features)}")
    print(f"  - Features: {len(normalized_features.columns) - 1}")
    
    # Feature summary
    feature_summary = feature_engineer.get_feature_summary(normalized_features)
    print(f"\n📊 Feature Summary:")
    print(f"  - Total providers: {feature_summary['total_providers']}")
    print(f"  - Total features: {feature_summary['total_features']}")
    
    # Show top features by variance (most informative)
    numeric_features = normalized_features.select_dtypes(include=[np.number])
    feature_variance = numeric_features.var().sort_values(ascending=False)
    
    print(f"\n🔝 Top 10 Most Variable Features (most informative):")
    for i, (feature, variance) in enumerate(feature_variance.head(10).items(), 1):
        if feature != 'provider_id':
            feature_display = feature.replace('_', ' ').title()
            print(f"  {i:2d}. {feature_display:<40} (variance: {variance:.4f})")
    
    # Step 9: Show Sample Providers
    print(f"\n👥 STEP 9: SAMPLE PROVIDER FEATURES")
    print("-" * 50)
    
    # Show a few sample providers with their features
    sample_providers = normalized_features.head(3)
    
    print("Sample of 3 providers with their feature values:")
    
    # Select a few key features to display
    key_features = ['provider_id']
    for col in normalized_features.columns:
        if col.endswith('_flag') and len(key_features) < 6:
            key_features.append(col)
    
    print(sample_providers[key_features].to_string(index=False))
    
    # Step 10: Save Results
    print(f"\n💾 STEP 10: SAVING RESULTS")
    print("-" * 50)
    
    # Save feature matrix
    output_file = "results/feature_matrix_walkthrough.csv"
    os.makedirs("results", exist_ok=True)
    normalized_features.to_csv(output_file, index=False)
    print(f"✓ Feature matrix saved to: {output_file}")
    
    # Save feature summary
    summary_file = "results/feature_summary_walkthrough.txt"
    with open(summary_file, 'w') as f:
        f.write("FEATURE ENGINEERING SUMMARY\n")
        f.write("=" * 30 + "\n\n")
        f.write(f"Total Providers: {len(normalized_features)}\n")
        f.write(f"Total Features: {len(normalized_features.columns) - 1}\n")
        f.write(f"Feature Categories:\n")
        f.write(f"  - Flag features: {len(flag_features)}\n")
        f.write(f"  - Count features: {len(count_features)}\n")
        f.write(f"  - Rate features: {len(rate_features)}\n")
        f.write(f"  - Derived features: {len(new_features)}\n")
        
        f.write(f"\nAll Features:\n")
        for i, feature in enumerate(sorted(normalized_features.columns), 1):
            if feature != 'provider_id':
                f.write(f"{i:2d}. {feature}\n")
    
    print(f"✓ Feature summary saved to: {summary_file}")
    
    print(f"\n" + "=" * 80)
    print("🎉 FEATURE ENGINEERING WALKTHROUGH COMPLETED!")
    print("=" * 80)
    print(f"The feature matrix is now ready for machine learning!")
    print(f"Next step: Train ML models using this feature matrix.")
    
    return normalized_features


if __name__ == "__main__":
    try:
        feature_matrix = step_by_step_feature_engineering()
        print(f"\nFeature matrix shape: {feature_matrix.shape}")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()