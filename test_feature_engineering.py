"""
Test script for Feature Engineering module.
Run: python test_feature_engineering.py
"""

import sys
import os
sys.path.insert(0, '.')

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer

def main():
    print("=" * 70)
    print("🔧 FEATURE ENGINEERING - STANDALONE TEST")
    print("=" * 70)
    
    try:
        # 1. Load data
        print("1. Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        
        print(f"   ✓ Loaded {len(data)} data tables")
        print(f"   ✓ Found {len(controlled_substances)} controlled substances")
        
        # 2. Initialize feature engineer
        print("\n2. Initializing Feature Engineer...")
        feature_engineer = FeatureEngineer()
        print("   ✓ Feature Engineer initialized with all 11 pattern detectors")
        
        # 3. Create feature matrix
        print("\n3. Creating feature matrix (this will run all patterns)...")
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        
        print(f"   ✓ Feature matrix created!")
        print(f"   📊 Shape: {feature_matrix.shape}")
        print(f"   👥 Providers: {len(feature_matrix)}")
        print(f"   🔢 Features: {len(feature_matrix.columns) - 1}")
        
        # 4. Show feature summary
        print("\n4. Feature Summary:")
        summary = feature_engineer.get_feature_summary(feature_matrix)
        
        print(f"   Total providers: {summary['total_providers']}")
        print(f"   Total features: {summary['total_features']}")
        
        # Show flag features
        flag_features = [f for f in summary['feature_names'] if f.endswith('_flag')]
        print(f"\n   🚩 Pattern Flags ({len(flag_features)}):")
        for flag in flag_features:
            flag_rate = summary['feature_statistics'].get(flag, {}).get('flag_rate', 0)
            print(f"     {flag}: {flag_rate:.1%} of providers flagged")
        
        # Show derived features
        derived_features = ['total_pattern_flags', 'pattern_diversity', 'total_activity_score']
        print(f"\n   📈 Derived Features:")
        for feature in derived_features:
            if feature in summary['feature_statistics']:
                stats = summary['feature_statistics'][feature]
                print(f"     {feature}: mean={stats['mean']:.2f}, max={stats['max']:.0f}")
        
        # 5. Normalize features
        print("\n5. Normalizing features...")
        normalized_matrix = feature_engineer.normalize_features(feature_matrix)
        print(f"   ✓ Features normalized using RobustScaler")
        print(f"   📊 Normalized shape: {normalized_matrix.shape}")
        
        # 6. Save results
        print("\n6. Saving results...")
        os.makedirs("results", exist_ok=True)
        
        feature_matrix.to_csv("results/feature_matrix_raw.csv", index=False)
        normalized_matrix.to_csv("results/feature_matrix_normalized.csv", index=False)
        
        print("   ✓ Raw feature matrix saved to: results/feature_matrix_raw.csv")
        print("   ✓ Normalized matrix saved to: results/feature_matrix_normalized.csv")
        
        # 7. Show top risk providers
        print("\n7. Top Risk Providers:")
        if 'total_pattern_flags' in feature_matrix.columns:
            top_risk = feature_matrix.nlargest(10, 'total_pattern_flags')
            print(f"   {'Provider ID':<12} {'Total Flags':<12} {'Pattern Diversity':<16}")
            print("   " + "-" * 50)
            
            for _, row in top_risk.iterrows():
                provider_id = row['provider_id']
                total_flags = row.get('total_pattern_flags', 0)
                diversity = row.get('pattern_diversity', 0)
                print(f"   {provider_id:<12} {total_flags:<12.0f} {diversity:<16.0f}")
        
        print(f"\n✅ Feature Engineering completed successfully!")
        print(f"\n💡 Next steps:")
        print(f"   → Use normalized matrix for machine learning models")
        print(f"   → Investigate high-risk providers with multiple flags")
        print(f"   → Run scoring module for risk prioritization")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()