"""
Feature engineering module for drug diversion detection.

Aggregates pattern detection results into provider-level feature matrix for ML.
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Any, Set, Optional
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

try:
    from .patterns import (
        HighVolumeDetector,
        LateNightActivityDetector,
        CancelledOrderDetector,
        ExcessiveWasteDetector,
        DoseEscalationDetector,
        NoWitnessDetector,
        ADCNoAdminDetector,
        PainNotDecreasedDetector,
        LargerPullDetector,
        NoAdmin60MinDetector,
        PostDischargeDetector
    )
except ImportError:
    
    import sys, os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    
    from drug_diversion_detection.patterns import (
        HighVolumeDetector,
        LateNightActivityDetector,
        CancelledOrderDetector,
        ExcessiveWasteDetector,
        DoseEscalationDetector,
        NoWitnessDetector,
        ADCNoAdminDetector,
        PainNotDecreasedDetector,
        LargerPullDetector,
        NoAdmin60MinDetector,
        PostDischargeDetector
    )

logger = logging.getLogger(__name__)


class FeatureEngineer:
   
    
    def __init__(self, config: Dict[str, Any] = None):
        
        self.config = config or {}
        self.scaler = RobustScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names: List[str] = []
        self.pattern_detectors = self._initialize_pattern_detectors()
        
    def _initialize_pattern_detectors(self) -> Dict[str, Any]:
        
        return {
            'high_volume': HighVolumeDetector(self.config),
            'late_night': LateNightActivityDetector(self.config),
            'cancelled_order': CancelledOrderDetector(self.config),
            'excessive_waste': ExcessiveWasteDetector(self.config),
            'dose_escalation': DoseEscalationDetector(self.config),
            'no_witness': NoWitnessDetector(self.config),
            'adc_no_admin': ADCNoAdminDetector(self.config),
            'pain_not_decreased': PainNotDecreasedDetector(self.config),
            'larger_pull': LargerPullDetector(self.config),
            'no_admin_60min': NoAdmin60MinDetector(self.config),
            'post_discharge': PostDischargeDetector(self.config)
        }
    
    def create_feature_matrix(self, data: Dict[str, pd.DataFrame], 
                            controlled_substances: Set[str]) -> pd.DataFrame:
        
        logger.info("Starting feature engineering pipeline")
        
        # Run all pattern detectors
        pattern_results = self._run_pattern_detectors(data, controlled_substances)
        
        # Aggregate results into feature matrix
        feature_matrix = self._aggregate_pattern_results(pattern_results)
        
        # Add derived features
        feature_matrix = self._add_derived_features(feature_matrix)
        
        # Handle missing values
        feature_matrix = self._handle_missing_values(feature_matrix)
        
        logger.info(f"Feature matrix created with {len(feature_matrix)} providers and {len(feature_matrix.columns)-1} features")
        
        return feature_matrix
    
    def _run_pattern_detectors(self, data: Dict[str, pd.DataFrame], 
                              controlled_substances: Set[str]) -> Dict[str, pd.DataFrame]:
       
        pattern_results = {}
        
        for pattern_name, detector in self.pattern_detectors.items():
            try:
                logger.info(f"Running {pattern_name} pattern detector")
                result = detector.detect_pattern(data, controlled_substances)
                
                if not result.empty:
                    pattern_results[pattern_name] = result
                    logger.info(f"{pattern_name}: {len(result)} providers analyzed")
                else:
                    logger.warning(f"{pattern_name}: No results returned")
                    
            except Exception as e:
                logger.error(f"Error running {pattern_name} detector: {str(e)}")
                
                continue
        
        return pattern_results
    
    def _aggregate_pattern_results(self, pattern_results: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        
        if not pattern_results:
            logger.warning("No pattern results to aggregate")
            return pd.DataFrame(columns=['provider_id'])
        
        # Start with all unique provider IDs, filtering out NA values
        all_providers = set()
        for result_df in pattern_results.values():
            if 'provider_id' in result_df.columns:
                # Filter out NA/null provider IDs before adding to set
                valid_providers = result_df['provider_id'].dropna().unique()
                all_providers.update(valid_providers)
        
        # Remove any remaining NA values and convert to sorted list
        clean_providers = [p for p in all_providers if pd.notna(p)]
        feature_matrix = pd.DataFrame({'provider_id': sorted(clean_providers)})
        
        # Merge each pattern's results
        for pattern_name, result_df in pattern_results.items():
            if result_df.empty or 'provider_id' not in result_df.columns:
                continue
                
            # Select relevant columns for features
            feature_cols = self._select_feature_columns(result_df, pattern_name)
            
            if feature_cols:
                pattern_features = result_df[['provider_id'] + feature_cols].copy()
                
                # Rename columns to include pattern prefix
                rename_dict = {col: f"{pattern_name}_{col}" for col in feature_cols}
                pattern_features.rename(columns=rename_dict, inplace=True)
                
                # Merge with main feature matrix
                feature_matrix = feature_matrix.merge(
                    pattern_features, 
                    on='provider_id', 
                    how='left'
                )
        
        return feature_matrix
    
    def _select_feature_columns(self, result_df: pd.DataFrame, pattern_name: str) -> List[str]:
        
        feature_column_patterns = {
            'high_volume': ['cs_admin_count', 'cs_admin_rate_per_day', 'cs_z_score', 'high_volume_flag'],
            'late_night': ['total_cs_transactions', 'late_night_transactions', 'late_night_ratio', 'late_night_flag'],
            'cancelled_order': ['total_cs_admin', 'cancelled_order_admin', 'cancelled_order_pct', 'cancelled_order_flag'],
            'excessive_waste': ['total_waste_events', 'excessive_waste_events', 'excessive_waste_pct', 'excessive_waste_flag'],
            'dose_escalation': ['dose_escalation_count', 'dose_escalation_pct', 'dose_escalation_flag'],
            'no_witness_1': ['no_witness_count', 'no_witness_pct', 'no_witness_flag'],
            'adc_no_admin': ['adc_pulls', 'unmatched_pulls', 'no_admin_pct', 'adc_no_admin_flag'],
            'pain_not_decreased': ['pain_admin_count', 'no_improvement_count', 'no_improvement_pct', 'pain_not_decreased_flag'],
            'larger_pull': ['total_pulls', 'larger_pulls', 'larger_pull_pct', 'larger_pull_flag'],
            'no_admin_60min': ['delayed_admin_count', 'delayed_admin_pct', 'no_admin_60min_flag'],
            'post_discharge': ['post_discharge_admin', 'post_discharge_flag']
        }
        
        # Get expected columns for this pattern
        expected_cols = feature_column_patterns.get(pattern_name, [])
        
        # Select columns that actually exist in the result DataFrame
        available_cols = [col for col in expected_cols if col in result_df.columns]
        
        # If no expected columns found, use heuristic selection
        if not available_cols:
            available_cols = self._heuristic_column_selection(result_df)
        
        return available_cols
    
    def _heuristic_column_selection(self, result_df: pd.DataFrame) -> List[str]:
       
        exclude_cols = {'provider_id', 'threshold', 'min_transactions_threshold', 
                       'min_events_threshold', 'count_threshold', 'rate_threshold',
                       'pct_threshold', 'ratio_threshold'}
        
        
        selected_cols = []
        for col in result_df.columns:
            if col in exclude_cols:
                continue
                
          
            if col.endswith('_flag'):
                selected_cols.append(col)
           
            elif result_df[col].dtype in ['int64', 'float64']:
                selected_cols.append(col)
        
        return selected_cols
    
    def _add_derived_features(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
       
        feature_matrix = feature_matrix.copy()
        
       
        flag_columns = [col for col in feature_matrix.columns if col.endswith('_flag')]
        if flag_columns:
            feature_matrix['total_pattern_flags'] = feature_matrix[flag_columns].sum(axis=1)
            feature_matrix['pattern_diversity'] = (feature_matrix[flag_columns] > 0).sum(axis=1)
        
       
        count_columns = [col for col in feature_matrix.columns 
                        if any(keyword in col.lower() for keyword in ['count', 'admin', 'pulls', 'events'])]
        
        if count_columns:
            
            numeric_counts = feature_matrix[count_columns].select_dtypes(include=[np.number])
            if not numeric_counts.empty:
                feature_matrix['total_activity_score'] = numeric_counts.sum(axis=1)
                feature_matrix['avg_activity_score'] = numeric_counts.mean(axis=1)
        
        
        pct_columns = [col for col in feature_matrix.columns 
                      if any(keyword in col.lower() for keyword in ['pct', 'ratio'])]
        
        if pct_columns:
            numeric_pcts = feature_matrix[pct_columns].select_dtypes(include=[np.number])
            if not numeric_pcts.empty:
                feature_matrix['avg_risk_percentage'] = numeric_pcts.mean(axis=1)
                feature_matrix['max_risk_percentage'] = numeric_pcts.max(axis=1)
        
        return feature_matrix
    
    def _handle_missing_values(self, feature_matrix: pd.DataFrame) -> pd.DataFrame:
       
        feature_matrix = feature_matrix.copy()
        
        # Separate provider_id from features
        provider_ids = feature_matrix['provider_id']
        features = feature_matrix.drop('provider_id', axis=1)
        
        if features.empty:
            return feature_matrix
        
        # Fill missing values differently for different column types
        for col in features.columns:
            if col.endswith('_flag'):
                # Flag columns: missing = 0 (not flagged)
                features[col] = features[col].fillna(0)
            elif 'count' in col.lower() or 'admin' in col.lower():
                # Count columns: missing = 0 (no activity)
                features[col] = features[col].fillna(0)
            elif 'pct' in col.lower() or 'ratio' in col.lower():
                # Percentage/ratio columns: missing = 0 (no percentage)
                features[col] = features[col].fillna(0)
            else:
                # Other numeric columns: use median imputation
                if features[col].dtype in ['int64', 'float64']:
                    median_value = features[col].median()
                    features[col] = features[col].fillna(median_value)
        
        # Recombine with provider IDs
        result = pd.concat([provider_ids, features], axis=1)
        
        # Log missing value handling summary
        missing_summary = features.isnull().sum()
        if missing_summary.sum() > 0:
            logger.info(f"Handled missing values: {missing_summary[missing_summary > 0].to_dict()}")
        
        return result
    
    def normalize_features(self, feature_matrix: pd.DataFrame, 
                          fit_scaler: bool = True) -> pd.DataFrame:
        
        if feature_matrix.empty:
            return feature_matrix
        
        feature_matrix = feature_matrix.copy()
        
        # Separate provider_id and flag columns from continuous features
        provider_ids = feature_matrix['provider_id']
        
        
        normalize_cols = []
        preserve_cols = []
        
        for col in feature_matrix.columns:
            if col == 'provider_id':
                continue
            elif col.endswith('_flag'):
                preserve_cols.append(col)
            else:
                normalize_cols.append(col)
        
        if not normalize_cols:
            logger.warning("No columns found for normalization")
            return feature_matrix
        
        # Apply normalization to continuous features
        continuous_features = feature_matrix[normalize_cols]
        
        if fit_scaler:
            normalized_features = self.scaler.fit_transform(continuous_features)
            logger.info("Fitted RobustScaler on feature matrix")
        else:
            normalized_features = self.scaler.transform(continuous_features)
            logger.info("Applied existing RobustScaler to feature matrix")
        
        
        normalized_df = pd.DataFrame(
            normalized_features, 
            columns=normalize_cols,
            index=feature_matrix.index
        )
        
        # Combine with preserved columns
        result_parts = [provider_ids.reset_index(drop=True)]
        
        if preserve_cols:
            preserved_df = feature_matrix[preserve_cols].reset_index(drop=True)
            result_parts.append(preserved_df)
        
        result_parts.append(normalized_df.reset_index(drop=True))
        
        result = pd.concat(result_parts, axis=1)
        
       
        self.feature_names = [col for col in result.columns if col != 'provider_id']
        
        logger.info(f"Normalized {len(normalize_cols)} continuous features using RobustScaler")
        
        return result
    
    def get_feature_names(self) -> List[str]:
        
        return self.feature_names.copy()
    
    def get_feature_summary(self, feature_matrix: pd.DataFrame) -> Dict[str, Any]:
        
        if feature_matrix.empty:
            return {}
        
      
        features = feature_matrix.drop('provider_id', axis=1, errors='ignore')
        
        summary = {
            'total_providers': len(feature_matrix),
            'total_features': len(features.columns),
            'feature_names': list(features.columns),
            'missing_values': features.isnull().sum().to_dict(),
            'feature_statistics': {}
        }
        
        
        for col in features.columns:
            if features[col].dtype in ['int64', 'float64']:
                col_stats = {
                    'mean': float(features[col].mean()),
                    'median': float(features[col].median()),
                    'std': float(features[col].std()),
                    'min': float(features[col].min()),
                    'max': float(features[col].max()),
                    'non_zero_count': int((features[col] != 0).sum())
                }
                
                if col.endswith('_flag'):
                    col_stats['flag_rate'] = float(features[col].mean())
                
                summary['feature_statistics'][col] = col_stats
        
        return summary


if __name__ == "__main__":
    
    import sys
    import os
    
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)
    sys.path.insert(0, parent_dir)
    
    from drug_diversion_detection.data import DataLoader
    
    print("=" * 70)
    print(" FEATURE ENGINEERING - STANDALONE TEST")
    print("=" * 70)
    
    try:
        
        print("1. Creating FeatureEngineer...")
        feature_engineer = FeatureEngineer()
        print("   ✓ FeatureEngineer created successfully")
        print(f"   ✓ Initialized {len(feature_engineer.pattern_detectors)} pattern detectors")
        
        
        print("\n2. Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        
        print(f"   ✓ Loaded {len(data)} data tables")
        print(f"   ✓ Found {len(controlled_substances)} controlled substances")
        
        
        print("\n3. Running feature engineering pipeline...")
        print("   → Running all pattern detectors...")
        print("   → Aggregating pattern results...")
        print("   → Creating derived features...")
        print("   → Handling missing values...")
        
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        
        if feature_matrix.empty:
            print("   No feature matrix generated")
            exit(1)
        
        
        print(f"\n" + "=" * 70)
        print(" FEATURE ENGINEERING RESULTS")
        print("=" * 70)
        
        print(f"\nFeature Matrix Summary:")
        print(f"  Total providers: {len(feature_matrix)}")
        print(f"  Total features: {len(feature_matrix.columns) - 1}")  
        print(f"  Matrix shape: {feature_matrix.shape}")
        
        
        feature_cols = [col for col in feature_matrix.columns if col != 'provider_id']
        
        # Categorize features
        flag_features = [col for col in feature_cols if col.endswith('_flag')]
        count_features = [col for col in feature_cols if any(keyword in col.lower() for keyword in ['count', 'admin', 'pulls', 'events'])]
        pct_features = [col for col in feature_cols if any(keyword in col.lower() for keyword in ['pct', 'ratio'])]
        derived_features = [col for col in feature_cols if any(keyword in col.lower() for keyword in ['total_', 'avg_', 'max_', 'diversity'])]
        
        print(f"\nFeature Categories:")
        print(f"  Flag features: {len(flag_features)}")
        print(f"  Count features: {len(count_features)}")
        print(f"  Percentage features: {len(pct_features)}")
        print(f"  Derived features: {len(derived_features)}")
        
        
        print(f"\n SAMPLE FEATURE MATRIX:")
        print("-" * 70)
        
        
        sample_cols = ['provider_id'] + flag_features[:5] + derived_features[:3]
        sample_cols = [col for col in sample_cols if col in feature_matrix.columns]
        
        if len(sample_cols) > 1:
            sample_data = feature_matrix[sample_cols].head(10)
            print(sample_data.to_string(index=False))
        
        
        print(f"\n FEATURE STATISTICS:")
        print("-" * 70)
        
        summary = feature_engineer.get_feature_summary(feature_matrix)
        
        if flag_features:
            print(f"\nFlag Feature Summary:")
            for flag_col in flag_features[:5]:  # Show first 5 flag features
                if flag_col in summary['feature_statistics']:
                    stats = summary['feature_statistics'][flag_col]
                    flag_rate = stats.get('flag_rate', 0) * 100
                    print(f"  {flag_col}: {flag_rate:.1f}% flagged ({stats['non_zero_count']} providers)")
        
        if derived_features:
            print(f"\nDerived Feature Summary:")
            for derived_col in derived_features[:3]:  # Show first 3 derived features
                if derived_col in summary['feature_statistics']:
                    stats = summary['feature_statistics'][derived_col]
                    print(f"  {derived_col}: mean={stats['mean']:.2f}, max={stats['max']:.2f}")
        
        
        print(f"\n4. Normalizing features...")
        normalized_matrix = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        
        print(f"    Applied RobustScaler normalization")
        print(f"    Normalized matrix shape: {normalized_matrix.shape}")
        
        
        print(f"\n" + "=" * 70)
        print(" SAVING FEATURE ENGINEERING RESULTS")
        print("=" * 70)
        
        os.makedirs("results", exist_ok=True)
        
        
        raw_output_file = "results/feature_matrix_raw.csv"
        feature_matrix.to_csv(raw_output_file, index=False)
        print(f" Raw feature matrix saved to: {raw_output_file}")
        
        
        normalized_output_file = "results/feature_matrix_normalized.csv"
        normalized_matrix.to_csv(normalized_output_file, index=False)
        print(f" Normalized feature matrix saved to: {normalized_output_file}")
        
        
        import json
        summary_output_file = "results/feature_engineering_summary.json"
        with open(summary_output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f" Feature summary saved to: {summary_output_file}")
        
        
        print(f"\n" + "=" * 70)
        print("FEATURE ENGINEERING COMPLETED!")
        print("=" * 70)
        
        print(f"\nWhat was accomplished:")
        print(f"   Ran {len(feature_engineer.pattern_detectors)} pattern detectors")
        print(f"   Created feature matrix with {len(feature_matrix)} providers")
        print(f"   Generated {len(feature_cols)} features across multiple categories")
        print(f"  Applied normalization for ML readiness")
        print(f"  Saved results for downstream analysis")
        
        total_flagged = sum(feature_matrix[col].sum() for col in flag_features if col in feature_matrix.columns)
        print(f"\nKey Insights:")
        print(f"   Total pattern flags across all providers: {total_flagged}")
        print(f"   Average flags per provider: {total_flagged / len(feature_matrix):.2f}")
        
        if 'total_pattern_flags' in feature_matrix.columns:
            high_risk_providers = (feature_matrix['total_pattern_flags'] >= 3).sum()
            print(f"   High-risk providers (3+ flags): {high_risk_providers}")
        
        print(f"\nNext steps:")
        print(f"   Use feature matrix for machine learning models")
        print(f"   Run scoring algorithms on normalized features")
        print(f"   Investigate high-risk providers identified")
        
    except Exception as e:
        print(f" Error during feature engineering: {str(e)}")
        import traceback
        traceback.print_exc()