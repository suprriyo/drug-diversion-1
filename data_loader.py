import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

class HealthcareDataLoader:
    
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def load_csv_files(self, file_paths: List[str]) -> Dict[str, pd.DataFrame]:
        
        datasets = {}
        
        for file_path in file_paths:
            try:
                df = pd.read_csv(file_path)
                dataset_name = file_path.split('/')[-1].replace('.csv', '')
                datasets[dataset_name] = df
                self.logger.info(f"Loaded {dataset_name}: {len(df)} records")
            except Exception as e:
                self.logger.error(f"Error loading {file_path}: {e}")
                
        return datasets
    
    def load_healthcare_data(self) -> Dict[str, pd.DataFrame]:
        
        file_paths = [
            'adc_transactions_injected_full.csv',
            'med_admin_injected_full.csv', 
            'med_order_acute_injected_full.csv',
            'med_dispense_injected_full.csv',
            'pain_doc_injected_full.csv',
            'personnel.csv',
            'med_catalog.csv'
        ]
        
        return self.load_csv_files(file_paths)
    
    def validate_required_columns(self, df: pd.DataFrame, required_cols: List[str], dataset_name: str) -> bool:
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            self.logger.error(f"{dataset_name} missing columns: {missing_cols}")
            return False
        return True

class ProviderAggregator:
    
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def aggregate_adc_transactions(self, adc_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate ADC transaction data by provider."""
        if 'user_id' not in adc_df.columns:
            self.logger.error("ADC data missing user_id column")
            return pd.DataFrame()
            
        
        adc_df['xact_dati'] = pd.to_datetime(adc_df['xact_dati'])
        
        
        adc_df['qty_numeric'] = pd.to_numeric(adc_df['qty'].str.extract(r'(\d+\.?\d*)')[0], errors='coerce')
        adc_df['waste_qty_numeric'] = pd.to_numeric(adc_df['waste_qty'], errors='coerce').fillna(0)
        
        
        adc_provider = adc_df.groupby('user_id').agg({
            'chg_id': 'count',  
            'qty_numeric': ['sum', 'mean'],  
            'waste_qty_numeric': ['sum', 'count'], 
            'inject_high_waste': 'sum',  
            'inject_larger_pull': 'sum',  
            'inject_post_discharge': 'sum',  
            'xact_dati': lambda x: self._calculate_temporal_features(x)
        }).reset_index()
        
        
        adc_provider.columns = ['provider_id', 'total_adc_transactions', 'total_qty_pulled', 
                               'avg_qty_per_pull', 'total_waste_qty', 'waste_transactions',
                               'injected_high_waste', 'injected_larger_pull', 
                               'injected_post_discharge', 'adc_late_night_ratio']
        
        return adc_provider
    
    def aggregate_med_admin(self, admin_df: pd.DataFrame) -> pd.DataFrame:
        """Aggregate medication administration data by provider."""
        if 'admin_prsnl_id' not in admin_df.columns:
            self.logger.error("Med admin data missing admin_prsnl_id column")
            return pd.DataFrame()
            
        
        admin_df['administration_dt_tm'] = pd.to_datetime(admin_df['administration_dt_tm'])
        
        
        admin_df['admin_amount_numeric'] = pd.to_numeric(
            admin_df['admin_amount'].str.extract(r'(\d+\.?\d*)')[0], errors='coerce'
        )
        
        
        admin_provider = admin_df.groupby('admin_prsnl_id').agg({
            'event_id': 'count',  
            'admin_amount_numeric': ['sum', 'mean'], 
            'inject_delayed': 'sum',  
            'administration_dt_tm': lambda x: self._calculate_temporal_features(x)
        }).reset_index()
        
        
        admin_provider.columns = ['provider_id', 'total_administrations', 'total_admin_amount',
                                 'avg_admin_amount', 'injected_delayed_admin', 'admin_late_night_ratio']
        
        return admin_provider
    
    def _calculate_temporal_features(self, datetime_series):
        """Calculate temporal pattern features from datetime series."""
        if len(datetime_series) == 0:
            return 0  
            
        
        dt_series = pd.to_datetime(datetime_series)
        
        
        late_night_mask = (dt_series.dt.hour >= 22) | (dt_series.dt.hour <= 6)
        late_night_count = late_night_mask.sum()
        
        
        return late_night_count / len(dt_series) if len(dt_series) > 0 else 0
    
    def combine_provider_data(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Combine all provider-level aggregated data."""
        provider_features = pd.DataFrame()
        
        
        if 'adc_transactions_injected_full' in datasets:
            adc_features = self.aggregate_adc_transactions(datasets['adc_transactions_injected_full'])
            provider_features = adc_features
        
        
        if 'med_admin_injected_full' in datasets:
            admin_features = self.aggregate_med_admin(datasets['med_admin_injected_full'])
            if not provider_features.empty:
                provider_features = provider_features.merge(
                    admin_features, on='provider_id', how='outer'
                )
            else:
                provider_features = admin_features
        
        
        provider_features = provider_features.fillna(0)
        
        self.logger.info(f"Combined provider features: {len(provider_features)} providers")
        return provider_features

if __name__ == "__main__":
    
    logging.basicConfig(level=logging.INFO)
    
    
    loader = HealthcareDataLoader()
    datasets = loader.load_healthcare_data()
    
    print("Loaded datasets:")
    for name, df in datasets.items():
        print(f"- {name}: {len(df)} records, {len(df.columns)} columns")
    
    
    aggregator = ProviderAggregator()
    provider_features = aggregator.combine_provider_data(datasets)
    
    print(f"\nProvider-level features:")
    print(f"- {len(provider_features)} providers")
    print(f"- {len(provider_features.columns)} features")
    print(f"\nFeature columns: {list(provider_features.columns)}")
    print(f"\nFirst few providers:")
    print(provider_features.head())
    
    
    provider_features.to_csv('provider_features_basic.csv', index=False)
    print(f"\nSaved provider features to 'provider_features_basic.csv'")
    
    
    print(f"\nBasic statistics:")
    print(f"- Average ADC transactions per provider: {provider_features['total_adc_transactions'].mean():.1f}")
    print(f"- Average administrations per provider: {provider_features['total_administrations'].mean():.1f}")
    print(f"- Providers with injected patterns:")
    print(f"  - High waste: {(provider_features['injected_high_waste'] > 0).sum()}")
    print(f"  - Larger pulls: {(provider_features['injected_larger_pull'] > 0).sum()}")
    print(f"  - Post discharge: {(provider_features['injected_post_discharge'] > 0).sum()}")
    print(f"  - Delayed admin: {(provider_features['injected_delayed_admin'] > 0).sum()}")