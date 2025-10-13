#!/usr/bin/env python3
"""
Example: How to Add/Remove Features and Retrain Model
This shows you exactly what to modify in feature_engineering.py
"""

# ============================================================================
# STEP 1: MODIFY FEATURES IN feature_engineering.py
# ============================================================================

"""
In drug_diversion_detection/feature_engineering.py, find the _select_feature_columns method
around line 164 and modify the feature_column_patterns dictionary:
"""

# ORIGINAL (around line 164):
feature_column_patterns_ORIGINAL = {
    'high_volume': ['cs_admin_count', 'cs_admin_rate_per_day', 'cs_z_score', 'high_volume_flag'],
    'late_night': ['total_cs_transactions', 'late_night_transactions', 'late_night_ratio', 'late_night_flag'],
    'cancelled_order': ['total_cs_admin', 'cancelled_order_admin', 'cancelled_order_pct', 'cancelled_order_flag'],
    'excessive_waste': ['total_waste_events', 'excessive_waste_events', 'excessive_waste_pct', 'excessive_waste_flag'],
    # ... other patterns
}

# MODIFIED EXAMPLE - Add/Remove features:
feature_column_patterns_MODIFIED = {
    # ADD MORE FEATURES to high_volume pattern:
    'high_volume': [
        'cs_admin_count', 
        'cs_admin_rate_per_day', 
        'cs_z_score', 
        'high_volume_flag',
        'weekend_admin_count',      # NEW FEATURE: Weekend activity
        'avg_dose_per_admin',       # NEW FEATURE: Average dose
        'unique_drug_count'         # NEW FEATURE: Drug variety
    ],
    
    # REMOVE FEATURES from late_night pattern:
    'late_night': [
        'late_night_ratio',         # KEEP: Main metric
        'late_night_flag'           # KEEP: Flag
        # REMOVED: 'total_cs_transactions', 'late_night_transactions'
    ],
    
    # ADD NEW PATTERN with custom features:
    'custom_pattern': [
        'custom_metric_1',
        'custom_metric_2', 
        'custom_flag'
    ],
    
    # REMOVE ENTIRE PATTERN (comment out or delete):
    # 'excessive_waste': [...],  # This pattern won't be used
    
    # Keep other patterns unchanged:
    'cancelled_order': ['total_cs_admin', 'cancelled_order_admin', 'cancelled_order_pct', 'cancelled_order_flag'],
    # ... etc
}

# ============================================================================
# STEP 2: ADD CUSTOM DERIVED FEATURES
# ============================================================================

"""
In the _add_derived_features method (around line 200), you can add custom features:
"""

def _add_derived_features_EXAMPLE(self, feature_matrix):
    feature_matrix = feature_matrix.copy()
    
    # EXISTING: Count total pattern flags
    flag_columns = [col for col in feature_matrix.columns if col.endswith('_flag')]
    if flag_columns:
        feature_matrix['total_pattern_flags'] = feature_matrix[flag_columns].sum(axis=1)
        feature_matrix['pattern_diversity'] = (feature_matrix[flag_columns] > 0).sum(axis=1)
    
    # ADD NEW DERIVED FEATURES:
    
    # 1. Risk intensity score
    if 'high_volume_cs_admin_count' in feature_matrix.columns and 'late_night_late_night_ratio' in feature_matrix.columns:
        feature_matrix['risk_intensity'] = (
            feature_matrix['high_volume_cs_admin_count'] * 
            feature_matrix['late_night_late_night_ratio']
        )
    
    # 2. Behavioral consistency score
    count_columns = [col for col in feature_matrix.columns if 'count' in col.lower()]
    if len(count_columns) > 1:
        feature_matrix['behavior_variance'] = feature_matrix[count_columns].std(axis=1)
    
    # 3. Weekend vs weekday ratio
    if 'weekend_admin_count' in feature_matrix.columns and 'high_volume_cs_admin_count' in feature_matrix.columns:
        feature_matrix['weekend_ratio'] = (
            feature_matrix['weekend_admin_count'] / 
            (feature_matrix['high_volume_cs_admin_count'] + 1)  # +1 to avoid division by zero
        )
    
    # 4. Composite risk score
    risk_features = ['high_volume_flag', 'late_night_flag', 'excessive_waste_flag']
    available_risk_features = [col for col in risk_features if col in feature_matrix.columns]
    if available_risk_features:
        feature_matrix['composite_risk'] = feature_matrix[available_risk_features].sum(axis=1)
    
    return feature_matrix

# ============================================================================
# STEP 3: FEATURE SELECTION AND FILTERING
# ============================================================================

"""
You can also add feature selection logic to remove low-importance features:
"""

def add_feature_selection_logic():
    """
    Add this method to FeatureEngineer class to automatically select best features
    """
    
    def select_important_features(self, feature_matrix, importance_threshold=0.01):
        """
        Remove features with low importance based on previous model training
        """
        # Load feature importance from previous training
        try:
            import json
            with open('results/model_metadata_default.json', 'r') as f:
                metadata = json.load(f)
                feature_importance = metadata.get('feature_importance', {})
            
            # Keep only important features
            important_features = [
                feature for feature, importance in feature_importance.items()
                if importance >= importance_threshold
            ]
            
            # Always keep provider_id and flag columns
            keep_columns = ['provider_id'] + [col for col in feature_matrix.columns if col.endswith('_flag')]
            important_features.extend(keep_columns)
            
            # Filter feature matrix
            available_important = [col for col in important_features if col in feature_matrix.columns]
            feature_matrix = feature_matrix[available_important]
            
            print(f"Feature selection: Kept {len(available_important)} important features")
            
        except Exception as e:
            print(f"Could not apply feature selection: {e}")
        
        return feature_matrix

print("=" * 70)
print("🔧 FEATURE MODIFICATION EXAMPLES")
print("=" * 70)
print()
print("To modify features:")
print("1. Edit drug_diversion_detection/feature_engineering.py")
print("2. Modify the feature_column_patterns dictionary")
print("3. Add custom derived features in _add_derived_features")
print("4. Run train_model.py to retrain with new features")
print()
print("Examples above show how to:")
print("✅ Add new features to existing patterns")
print("✅ Remove features from patterns") 
print("✅ Add entirely new patterns")
print("✅ Remove entire patterns")
print("✅ Create custom derived features")
print("✅ Add feature selection logic")
print()
print("After modifying features, run:")
print("  python train_model.py")
print("  python compare_models.py")