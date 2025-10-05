import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List, Optional
import logging

class DataPreprocessor:
   
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.scaler = None
        self.feature_columns = None
        
    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        
        
        self.logger.info("Handling missing values in provider features...")
        
        df_processed = df.copy()
        
        # Get numeric columns (excluding provider_id)
        numeric_columns = df_processed.select_dtypes(include=[np.number]).columns.tolist()
        if 'provider_id' in numeric_columns:
            numeric_columns.remove('provider_id')
        
        # Log missing value statistics before processing
        missing_stats = df_processed[numeric_columns].isnull().sum()
        if missing_stats.sum() > 0:
            self.logger.info(f"Missing values found:")
            for col, count in missing_stats[missing_stats > 0].items():
                self.logger.info(f"  {col}: {count} missing values")
        
        # Strategy 1: Fill ratio/percentage features with 0.0
        # These represent absence of the behavior when missing
        ratio_features = [col for col in numeric_columns if 
                         any(suffix in col for suffix in ['_ratio', '_pct', '_percent'])]
        
        for col in ratio_features:
            df_processed[col] = df_processed[col].fillna(0.0)
            
        # Strategy 2: Fill count features with 0
        # These represent no events when missing
        count_features = [col for col in numeric_columns if 
                         any(suffix in col for suffix in ['_count', '_total', '_admins'])]
        
        for col in count_features:
            df_processed[col] = df_processed[col].fillna(0)
            
        # Strategy 3: Fill delay/time features with median
        # Use median for temporal features to avoid bias
        time_features = [col for col in numeric_columns if 
                        any(suffix in col for suffix in ['_delay', '_mean', '_time'])]
        
        for col in time_features:
            if df_processed[col].isnull().sum() > 0:
                median_value = df_processed[col].median()
                df_processed[col] = df_processed[col].fillna(median_value)
                self.logger.info(f"Filled {col} missing values with median: {median_value:.2f}")
        
        # Strategy 4: Fill any remaining numeric features with 0
        remaining_numeric = [col for col in numeric_columns if 
                           col not in ratio_features + count_features + time_features]
        
        for col in remaining_numeric:
            df_processed[col] = df_processed[col].fillna(0)
        
        # Verify no missing values remain in numeric columns
        remaining_missing = df_processed[numeric_columns].isnull().sum().sum()
        if remaining_missing > 0:
            self.logger.warning(f"Still have {remaining_missing} missing values after processing")
        else:
            self.logger.info("All missing values handled successfully")
            
        return df_processed
    
    def encode_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode categorical features appropriately.
        
        Args:
            df: DataFrame with provider features
            
        Returns:
            DataFrame with categorical features encoded
        """
        self.logger.info("Encoding categorical features...")
        
        df_processed = df.copy()
        
        # Identify categorical columns
        categorical_columns = df_processed.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Remove provider_id if it's treated as categorical
        if 'provider_id' in categorical_columns:
            categorical_columns.remove('provider_id')
        
        if not categorical_columns:
            self.logger.info("No categorical features found to encode")
            return df_processed
        
        # For binary categorical features, encode as 0/1
        for col in categorical_columns:
            unique_values = df_processed[col].dropna().unique()
            
            if len(unique_values) == 2:
                # Binary encoding
                self.logger.info(f"Binary encoding {col}: {unique_values}")
                df_processed[col] = df_processed[col].map({
                    unique_values[0]: 0,
                    unique_values[1]: 1
                }).fillna(0)  # Fill NaN with 0
                
            elif len(unique_values) <= 5:
                # One-hot encoding for low cardinality
                self.logger.info(f"One-hot encoding {col}: {unique_values}")
                dummies = pd.get_dummies(df_processed[col], prefix=col, dummy_na=True)
                df_processed = pd.concat([df_processed.drop(col, axis=1), dummies], axis=1)
                
            else:
                # For high cardinality, use frequency encoding
                self.logger.info(f"Frequency encoding {col} (cardinality: {len(unique_values)})")
                freq_map = df_processed[col].value_counts(normalize=True).to_dict()
                df_processed[col] = df_processed[col].map(freq_map).fillna(0)
        
        return df_processed
    
    def validate_features(self, df: pd.DataFrame) -> bool:
        """
        Validate that features are ready for scaling.
        
        Args:
            df: DataFrame with provider features
            
        Returns:
            True if validation passes, False otherwise
        """
        self.logger.info("Validating features before scaling...")
        
        # Check for provider_id column
        if 'provider_id' not in df.columns:
            self.logger.error("Missing provider_id column")
            return False
        
        # Check for minimum number of providers
        if len(df) < 10:
            self.logger.error(f"Insufficient providers for analysis: {len(df)} (minimum: 10)")
            return False
        
        # Get feature columns (excluding provider_id)
        feature_cols = [col for col in df.columns if col != 'provider_id']
        
        if len(feature_cols) == 0:
            self.logger.error("No feature columns found")
            return False
        
        # Check for infinite values
        numeric_cols = df[feature_cols].select_dtypes(include=[np.number]).columns
        inf_counts = np.isinf(df[numeric_cols]).sum().sum()
        if inf_counts > 0:
            self.logger.error(f"Found {inf_counts} infinite values in features")
            return False
        
        # Check for missing values
        missing_counts = df[feature_cols].isnull().sum().sum()
        if missing_counts > 0:
            self.logger.error(f"Found {missing_counts} missing values in features")
            return False
        
        # Check for constant features (no variance)
        constant_features = []
        for col in numeric_cols:
            if df[col].nunique() <= 1:
                constant_features.append(col)
        
        if constant_features:
            self.logger.warning(f"Found constant features (will be removed): {constant_features}")
        
        self.logger.info(f"Feature validation passed: {len(df)} providers, {len(feature_cols)} features")
        return True
    
    def remove_constant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Remove features with no variance (constant values).
        
        Args:
            df: DataFrame with provider features
            
        Returns:
            DataFrame with constant features removed
        """
        df_processed = df.copy()
        feature_cols = [col for col in df_processed.columns if col != 'provider_id']
        
        # Identify constant features
        constant_features = []
        for col in feature_cols:
            if df_processed[col].nunique() <= 1:
                constant_features.append(col)
        
        if constant_features:
            self.logger.info(f"Removing {len(constant_features)} constant features: {constant_features}")
            df_processed = df_processed.drop(columns=constant_features)
        
        return df_processed
    
    def scale_features(self, df: pd.DataFrame, fit_scaler: bool = True) -> Tuple[np.ndarray, StandardScaler, List[str]]:
        """
        Scale features using StandardScaler for z-score normalization.
        
        Args:
            df: DataFrame with provider features
            fit_scaler: Whether to fit the scaler (True for training, False for inference)
            
        Returns:
            Tuple of (scaled_features_array, fitted_scaler, feature_column_names)
        """
        self.logger.info("Scaling features using StandardScaler...")
        
        # Get feature columns (excluding provider_id)
        feature_columns = [col for col in df.columns if col != 'provider_id']
        
        if len(feature_columns) == 0:
            raise ValueError("No feature columns found for scaling")
        
        # Extract feature matrix
        feature_matrix = df[feature_columns].values
        
        # Initialize or use existing scaler
        if fit_scaler or self.scaler is None:
            self.scaler = StandardScaler()
            scaled_features = self.scaler.fit_transform(feature_matrix)
            self.feature_columns = feature_columns
            self.logger.info(f"Fitted StandardScaler on {len(feature_columns)} features")
        else:
            if self.scaler is None:
                raise ValueError("Scaler not fitted. Set fit_scaler=True for first use.")
            scaled_features = self.scaler.transform(feature_matrix)
            self.logger.info(f"Applied existing StandardScaler to {len(feature_columns)} features")
        
        # Log scaling statistics
        self.logger.info(f"Scaled feature matrix shape: {scaled_features.shape}")
        self.logger.info(f"Scaled features - mean: {scaled_features.mean():.6f}, std: {scaled_features.std():.6f}")
        
        return scaled_features, self.scaler, feature_columns
    
    def preprocess_for_isolation_forest(self, df: pd.DataFrame, fit_scaler: bool = True) -> Dict:
        """
        Complete preprocessing pipeline for Isolation Forest.
        
        Args:
            df: DataFrame with provider features
            fit_scaler: Whether to fit the scaler
            
        Returns:
            Dictionary containing processed data and metadata
        """
        self.logger.info("Starting complete preprocessing pipeline...")
        
        # Step 1: Handle missing values
        df_no_missing = self.handle_missing_values(df)
        
        # Step 2: Encode categorical features
        df_encoded = self.encode_categorical_features(df_no_missing)
        
        # Step 3: Remove constant features
        df_clean = self.remove_constant_features(df_encoded)
        
        # Step 4: Validate features
        if not self.validate_features(df_clean):
            raise ValueError("Feature validation failed")
        
        # Step 5: Scale features
        scaled_features, scaler, feature_columns = self.scale_features(df_clean, fit_scaler)
        
        # Prepare results
        results = {
            'scaled_features': scaled_features,
            'scaler': scaler,
            'feature_columns': feature_columns,
            'provider_ids': df_clean['provider_id'].values,
            'processed_dataframe': df_clean,
            'n_providers': len(df_clean),
            'n_features': len(feature_columns)
        }
        
        self.logger.info(f"Preprocessing complete: {results['n_providers']} providers, {results['n_features']} features")
        
        return results
    
    def get_feature_importance_mapping(self) -> Dict[int, str]:
        
        if self.feature_columns is None:
            raise ValueError("No feature columns available. Run preprocessing first.")
        
        return {i: name for i, name in enumerate(self.feature_columns)}
    
    def inverse_transform_features(self, scaled_features: np.ndarray) -> np.ndarray:
        
        if self.scaler is None:
            raise ValueError("Scaler not fitted. Run preprocessing first.")
        
        return self.scaler.inverse_transform(scaled_features)


if __name__ == "__main__":
    
    logging.basicConfig(level=logging.INFO)
    
    
    try:
        provider_features = pd.read_csv('provider_features_basic.csv')
        print(f"Loaded provider features: {len(provider_features)} providers")
        print(f"Feature columns: {list(provider_features.columns)}")
        
        # Initialize preprocessor
        preprocessor = DataPreprocessor()
        
        # Run complete preprocessing pipeline
        results = preprocessor.preprocess_for_isolation_forest(provider_features)
        
        print(f"\nPreprocessing Results:")
        print(f"- Providers: {results['n_providers']}")
        print(f"- Features: {results['n_features']}")
        print(f"- Scaled features shape: {results['scaled_features'].shape}")
        print(f"- Feature columns: {results['feature_columns']}")
        

        print(f"\nScaled feature statistics:")
        print(f"- Mean: {results['scaled_features'].mean():.6f}")
        print(f"- Std: {results['scaled_features'].std():.6f}")
        print(f"- Min: {results['scaled_features'].min():.6f}")
        print(f"- Max: {results['scaled_features'].max():.6f}")
        
        
        feature_mapping = preprocessor.get_feature_importance_mapping()
        print(f"\nFeature mapping (first 5):")
        for i in range(min(5, len(feature_mapping))):
            print(f"  {i}: {feature_mapping[i]}")
        
        print("\nPreprocessing pipeline test completed successfully!")
        
    except FileNotFoundError:
        print("provider_features_basic.csv not found. Run feature engineering first.")
        print("Creating sample data for testing...")
        
        
        np.random.seed(42)
        n_providers = 100
        
        sample_data = {
            'provider_id': range(1, n_providers + 1),
            'cs_total_admins': np.random.poisson(50, n_providers),
            'late_night_ratio': np.random.beta(2, 8, n_providers),
            'cancelled_admin_pct': np.random.beta(1, 20, n_providers),
            'waste_ratio': np.random.beta(1, 10, n_providers),
            'dose_escalation_pct': np.random.beta(1, 15, n_providers),
            'missing_cosign_pct': np.random.beta(1, 30, n_providers),
            'adc_only_pull_pct': np.random.beta(1, 12, n_providers),
            'pain_not_decreased_pct': np.random.beta(2, 8, n_providers),
            'qty_excess_ratio': np.random.beta(1, 20, n_providers),
            'delay_mean': np.random.gamma(2, 2, n_providers),
            'post_discharge_pull_pct': np.random.beta(1, 50, n_providers),
            'waste_volume_total': np.random.gamma(3, 10, n_providers)
        }
        
        
        sample_df = pd.DataFrame(sample_data)
        
        
        for col in ['late_night_ratio', 'delay_mean', 'waste_volume_total']:
            missing_indices = np.random.choice(n_providers, size=5, replace=False)
            sample_df.loc[missing_indices, col] = np.nan
        
        print(f"Created sample data: {len(sample_df)} providers")
        
        
        preprocessor = DataPreprocessor()
        results = preprocessor.preprocess_for_isolation_forest(sample_df)
        
        print(f"\nSample preprocessing results:")
        print(f"- Providers: {results['n_providers']}")
        print(f"- Features: {results['n_features']}")
        print(f"- Scaled features shape: {results['scaled_features'].shape}")
        
        print("\nSample preprocessing test completed successfully!")