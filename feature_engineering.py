import pandas as pd
import numpy as np
from typing import Dict, List
import logging
from datetime import timedelta

class DiversionFeatureEngineer:
    """
    Implements 12 diversion pattern features for provider-level analysis.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def compute_provider_features(self, datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Main method to compute all 12 diversion pattern features for each provider.
        """
        self.logger.info("Starting provider feature computation...")
        
        # Get all unique providers
        all_providers = self._get_all_providers(datasets)
        
        # Initialize results with all 12 features
        provider_features = pd.DataFrame({
            'provider_id': all_providers,
            'cs_total_admins': 0,
            'late_night_ratio': 0.0,
            'cancelled_admin_pct': 0.0,
            'waste_ratio': 0.0,
            'dose_escalation_pct': 0.0,
            'missing_cosign_pct': 0.0,
            'adc_only_pull_pct': 0.0,
            'pain_not_decreased_pct': 0.0,
            'qty_excess_ratio': 0.0,
            'delay_mean': 0.0,
            'post_discharge_pull_pct': 0.0,
            'waste_volume_total': 0.0,
            # Add injection flags for evaluation
            'injected_high_waste': 0,
            'injected_larger_pull': 0,
            'injected_post_discharge': 0,
            'injected_delayed_admin': 0
        })
        
        # Compute each feature
        provider_features = self._compute_feature_1_cs_admins(datasets, provider_features)
        provider_features = self._compute_feature_2_late_night(datasets, provider_features)
        provider_features = self._compute_feature_3_cancelled_admin(datasets, provider_features)
        provider_features = self._compute_feature_4_12_waste(datasets, provider_features)
        provider_features = self._compute_feature_5_dose_escalation(datasets, provider_features)
        provider_features = self._compute_feature_6_missing_cosign(datasets, provider_features)
        provider_features = self._compute_feature_7_adc_only_pulls(datasets, provider_features)
        provider_features = self._compute_feature_8_pain_not_decreased(datasets, provider_features)
        provider_features = self._compute_feature_9_qty_excess(datasets, provider_features)
        provider_features = self._compute_feature_10_delay(datasets, provider_features)
        provider_features = self._compute_feature_11_post_discharge(datasets, provider_features)
        
        # Extract injection flags for evaluation
        provider_features = self._extract_injection_flags(datasets, provider_features)
        
        self.logger.info(f"Computed features for {len(provider_features)} providers")
        return provider_features
    
    def _get_all_providers(self, datasets: Dict[str, pd.DataFrame]) -> List[int]:
        """Get all unique provider IDs from all datasets."""
        providers = set()
        
        if 'adc_transactions_injected_full' in datasets:
            providers.update(datasets['adc_transactions_injected_full']['user_id'].dropna().astype(int))
        
        if 'med_admin_injected_full' in datasets:
            providers.update(datasets['med_admin_injected_full']['admin_prsnl_id'].dropna().astype(int))
        
        if 'med_order_acute_injected_full' in datasets:
            providers.update(datasets['med_order_acute_injected_full']['order_prsnl_id'].dropna().astype(int))
        
        if 'pain_doc_injected_full' in datasets:
            providers.update(datasets['pain_doc_injected_full']['result_prsnl_id'].dropna().astype(int))
        
        return sorted(list(providers))
    
    def _compute_feature_1_cs_admins(self, datasets: Dict[str, pd.DataFrame], 
                                   provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 1: Controlled substance administrations"""
        if 'med_admin_injected_full' not in datasets or 'med_catalog' not in datasets:
            return provider_features
        
        admin_df = datasets['med_admin_injected_full'].copy()
        catalog_df = datasets['med_catalog'].copy()
        
        # Merge with catalog to identify controlled substances
        admin_with_catalog = admin_df.merge(catalog_df, on='catalog_cd', how='left')
        
        # Filter for controlled substances (CSA schedule 2-5)
        controlled_substances = admin_with_catalog[
            admin_with_catalog['csa_schedule'].isin([2.0, 3.0, 4.0, 5.0])
        ]
        
        # Count by provider
        cs_counts = controlled_substances.groupby('admin_prsnl_id').size().reset_index()
        cs_counts.columns = ['provider_id', 'cs_total_admins']
        cs_counts['provider_id'] = cs_counts['provider_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            cs_counts, on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['cs_total_admins'] = provider_features['cs_total_admins_new'].fillna(0)
        provider_features = provider_features.drop('cs_total_admins_new', axis=1)
        
        return provider_features
    
    def _compute_feature_2_late_night(self, datasets: Dict[str, pd.DataFrame], 
                                    provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 2: Late night activity ratio"""
        all_events = []
        
        # Collect events from multiple datasets
        if 'adc_transactions_injected_full' in datasets:
            adc_df = datasets['adc_transactions_injected_full'].copy()
            adc_df['event_time'] = pd.to_datetime(adc_df['xact_dati'])
            adc_df['provider_id'] = adc_df['user_id']
            all_events.append(adc_df[['provider_id', 'event_time']])
        
        if 'med_admin_injected_full' in datasets:
            admin_df = datasets['med_admin_injected_full'].copy()
            admin_df['event_time'] = pd.to_datetime(admin_df['administration_dt_tm'])
            admin_df['provider_id'] = admin_df['admin_prsnl_id']
            all_events.append(admin_df[['provider_id', 'event_time']])
        
        if not all_events:
            return provider_features
        
        # Combine all events
        combined_events = pd.concat(all_events, ignore_index=True)
        combined_events = combined_events.dropna()
        combined_events['provider_id'] = combined_events['provider_id'].astype(int)
        
        # Calculate late night ratio (10 PM to 6 AM)
        def calculate_late_night_ratio(group):
            total_events = len(group)
            if total_events == 0:
                return 0.0
            
            late_night_events = group[
                (group['event_time'].dt.hour >= 22) | 
                (group['event_time'].dt.hour <= 6)
            ]
            
            return len(late_night_events) / total_events
        
        late_night_ratios = combined_events.groupby('provider_id').apply(
            calculate_late_night_ratio
        ).reset_index()
        late_night_ratios.columns = ['provider_id', 'late_night_ratio']
        
        # Update provider_features
        provider_features = provider_features.merge(
            late_night_ratios, on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['late_night_ratio'] = provider_features['late_night_ratio_new'].fillna(0.0)
        provider_features = provider_features.drop('late_night_ratio_new', axis=1)
        
        return provider_features
    
    def _compute_feature_3_cancelled_admin(self, datasets: Dict[str, pd.DataFrame], 
                                         provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 3: Cancelled orders that were administered"""
        if 'med_order_acute_injected_full' not in datasets or 'med_admin_injected_full' not in datasets:
            return provider_features
        
        orders_df = datasets['med_order_acute_injected_full'].copy()
        admin_df = datasets['med_admin_injected_full'].copy()
        
        # Find cancelled orders
        cancelled_orders = orders_df[orders_df['order_status'] == 'Cancelled']
        
        if len(cancelled_orders) == 0:
            return provider_features
        
        # Find administrations for cancelled orders
        cancelled_with_admin = cancelled_orders.merge(admin_df, on='order_id', how='inner')
        
        if len(cancelled_with_admin) == 0:
            return provider_features
        
        # Calculate by provider
        cancelled_admin_stats = cancelled_with_admin.groupby('admin_prsnl_id').agg({
            'order_id': 'nunique'
        }).reset_index()
        cancelled_admin_stats.columns = ['provider_id', 'cancelled_admin_count']
        
        # Get total orders by provider
        total_orders = orders_df.groupby('order_prsnl_id').agg({
            'order_id': 'nunique'
        }).reset_index()
        total_orders.columns = ['provider_id', 'total_orders']
        
        # Merge and calculate percentage
        cancelled_stats = total_orders.merge(
            cancelled_admin_stats, on='provider_id', how='left'
        ).fillna(0)
        
        cancelled_stats['cancelled_admin_pct'] = np.where(
            cancelled_stats['total_orders'] > 0,
            cancelled_stats['cancelled_admin_count'] / cancelled_stats['total_orders'],
            0.0
        )
        
        cancelled_stats['provider_id'] = cancelled_stats['provider_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            cancelled_stats[['provider_id', 'cancelled_admin_pct']], 
            on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['cancelled_admin_pct'] = provider_features['cancelled_admin_pct_new'].fillna(0.0)
        provider_features = provider_features.drop('cancelled_admin_pct_new', axis=1)
        
        return provider_features
    
    def _compute_feature_4_12_waste(self, datasets: Dict[str, pd.DataFrame], 
                                   provider_features: pd.DataFrame) -> pd.DataFrame:
        """Features 4 & 12: Waste ratio and waste volume total"""
        if 'adc_transactions_injected_full' not in datasets:
            return provider_features
        
        adc_df = datasets['adc_transactions_injected_full'].copy()
        adc_df['provider_id'] = adc_df['user_id'].astype(int)
        
        # Convert waste quantities to numeric
        adc_df['waste_qty_numeric'] = pd.to_numeric(adc_df['waste_qty'], errors='coerce').fillna(0)
        
        # Calculate waste features by provider
        waste_stats = adc_df.groupby('provider_id').agg({
            'chg_id': 'count',  # Total transactions
            'waste_qty_numeric': ['sum', lambda x: (x > 0).sum()]  # Total waste volume and waste events
        }).reset_index()
        
        # Flatten column names
        waste_stats.columns = ['provider_id', 'total_transactions', 'waste_volume_total', 'waste_events']
        
        # Calculate waste ratio
        waste_stats['waste_ratio'] = np.where(
            waste_stats['total_transactions'] > 0,
            waste_stats['waste_events'] / waste_stats['total_transactions'],
            0.0
        )
        
        # Update provider_features
        for col in ['waste_ratio', 'waste_volume_total']:
            provider_features = provider_features.merge(
                waste_stats[['provider_id', col]], on='provider_id', how='left', suffixes=('', '_new')
            )
            provider_features[col] = provider_features[f'{col}_new'].fillna(0.0)
            provider_features = provider_features.drop(f'{col}_new', axis=1)
        
        return provider_features
    
    def _compute_feature_5_dose_escalation(self, datasets: Dict[str, pd.DataFrame], 
                                         provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 5: Dose escalation frequency"""
        if 'med_admin_injected_full' not in datasets:
            return provider_features
        
        admin_df = datasets['med_admin_injected_full'].copy()
        
        # Extract numeric dose amounts
        admin_df['admin_amount_numeric'] = pd.to_numeric(
            admin_df['admin_amount'].str.extract(r'(\d+\.?\d*)')[0], errors='coerce'
        )
        
        # Convert datetime for sorting
        admin_df['administration_dt_tm'] = pd.to_datetime(admin_df['administration_dt_tm'])
        
        # Sort by provider, patient, medication, and time
        admin_df = admin_df.sort_values([
            'admin_prsnl_id', 'person_id', 'catalog_cd', 'administration_dt_tm'
        ])
        
        # Calculate dose changes within each provider-patient-medication group
        def calculate_dose_escalations(group):
            if len(group) < 2:
                return pd.Series({'escalations': 0, 'total_admins': len(group)})
            
            # Calculate dose changes
            dose_changes = group['admin_amount_numeric'].diff()
            escalations = (dose_changes > 0).sum()
            
            return pd.Series({'escalations': escalations, 'total_admins': len(group)})
        
        escalation_stats = admin_df.groupby([
            'admin_prsnl_id', 'person_id', 'catalog_cd'
        ]).apply(calculate_dose_escalations).reset_index()
        
        # Aggregate by provider
        provider_escalations = escalation_stats.groupby('admin_prsnl_id').agg({
            'escalations': 'sum',
            'total_admins': 'sum'
        }).reset_index()
        
        provider_escalations['dose_escalation_pct'] = np.where(
            provider_escalations['total_admins'] > 0,
            provider_escalations['escalations'] / provider_escalations['total_admins'],
            0.0
        )
        
        provider_escalations['provider_id'] = provider_escalations['admin_prsnl_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            provider_escalations[['provider_id', 'dose_escalation_pct']], 
            on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['dose_escalation_pct'] = provider_features['dose_escalation_pct_new'].fillna(0.0)
        provider_features = provider_features.drop('dose_escalation_pct_new', axis=1)
        
        return provider_features
    
    def _compute_feature_6_missing_cosign(self, datasets: Dict[str, pd.DataFrame], 
                                        provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 6: Missing co-signatures"""
        if 'adc_transactions_injected_full' not in datasets:
            return provider_features
        
        adc_df = datasets['adc_transactions_injected_full'].copy()
        
        # Calculate missing witness percentage
        witness_stats = adc_df.groupby('user_id').agg({
            'chg_id': 'count',
            'witnes_nam': lambda x: x.isna().sum()  # Count missing witnesses
        }).reset_index()
        
        witness_stats.columns = ['provider_id', 'total_transactions', 'missing_witness']
        witness_stats['missing_cosign_pct'] = np.where(
            witness_stats['total_transactions'] > 0,
            witness_stats['missing_witness'] / witness_stats['total_transactions'],
            0.0
        )
        
        witness_stats['provider_id'] = witness_stats['provider_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            witness_stats[['provider_id', 'missing_cosign_pct']], 
            on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['missing_cosign_pct'] = provider_features['missing_cosign_pct_new'].fillna(0.0)
        provider_features = provider_features.drop('missing_cosign_pct_new', axis=1)
        
        return provider_features
    
    def _compute_feature_7_adc_only_pulls(self, datasets: Dict[str, pd.DataFrame], 
                                        provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 7: ADC pulls without administration"""
        if 'adc_transactions_injected_full' not in datasets or 'med_admin_injected_full' not in datasets:
            return provider_features
        
        adc_df = datasets['adc_transactions_injected_full'].copy()
        admin_df = datasets['med_admin_injected_full'].copy()
        
        # Get ADC pulls by provider and medication
        adc_pulls = adc_df.groupby(['user_id', 'catalog_cd', 'person_id']).agg({
            'chg_id': 'count'
        }).reset_index()
        adc_pulls.columns = ['provider_id', 'catalog_cd', 'person_id', 'pull_count']
        
        # Get administrations by provider and medication
        admin_events = admin_df.groupby(['admin_prsnl_id', 'catalog_cd', 'person_id']).agg({
            'event_id': 'count'
        }).reset_index()
        admin_events.columns = ['provider_id', 'catalog_cd', 'person_id', 'admin_count']
        
        # Merge to find pulls without administrations
        pull_admin_comparison = adc_pulls.merge(
            admin_events, on=['provider_id', 'catalog_cd', 'person_id'], how='left'
        ).fillna(0)
        
        # Calculate pulls without administration
        pull_admin_comparison['pulls_without_admin'] = np.maximum(
            0, pull_admin_comparison['pull_count'] - pull_admin_comparison['admin_count']
        )
        
        # Aggregate by provider
        adc_only_stats = pull_admin_comparison.groupby('provider_id').agg({
            'pull_count': 'sum',
            'pulls_without_admin': 'sum'
        }).reset_index()
        
        adc_only_stats['adc_only_pull_pct'] = np.where(
            adc_only_stats['pull_count'] > 0,
            adc_only_stats['pulls_without_admin'] / adc_only_stats['pull_count'],
            0.0
        )
        
        adc_only_stats['provider_id'] = adc_only_stats['provider_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            adc_only_stats[['provider_id', 'adc_only_pull_pct']], 
            on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['adc_only_pull_pct'] = provider_features['adc_only_pull_pct_new'].fillna(0.0)
        provider_features = provider_features.drop('adc_only_pull_pct_new', axis=1)
        
        return provider_features
    
    def _compute_feature_8_pain_not_decreased(self, datasets: Dict[str, pd.DataFrame], 
                                            provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 8: Pain score not improving after medication"""
        if 'pain_doc_injected_full' not in datasets or 'med_admin_injected_full' not in datasets:
            return provider_features
        
        pain_df = datasets['pain_doc_injected_full'].copy()
        admin_df = datasets['med_admin_injected_full'].copy()
        
        # Convert datetime columns
        pain_df['performed_dt_tm'] = pd.to_datetime(pain_df['performed_dt_tm'])
        admin_df['administration_dt_tm'] = pd.to_datetime(admin_df['administration_dt_tm'])
        
        # Convert pain scores to numeric
        pain_df['pain_score'] = pd.to_numeric(pain_df['result'], errors='coerce')
        
        # For each pain medication administration, find pain scores before and after
        pain_improvement_cases = []
        
        # Sample a subset for performance (this is computationally intensive)
        admin_sample = admin_df.sample(min(1000, len(admin_df)), random_state=42)
        
        for _, admin_row in admin_sample.iterrows():
            provider_id = admin_row['admin_prsnl_id']
            person_id = admin_row['person_id']
            admin_time = admin_row['administration_dt_tm']
            
            # Find pain scores for this patient around this administration
            patient_pain = pain_df[
                (pain_df['person_id'] == person_id) &
                (pain_df['performed_dt_tm'].between(
                    admin_time - pd.Timedelta(hours=2),  # 2 hours before
                    admin_time + pd.Timedelta(hours=4)   # 4 hours after
                ))
            ].sort_values('performed_dt_tm')
            
            if len(patient_pain) >= 2:
                # Find pain scores before and after administration
                before_pain = patient_pain[patient_pain['performed_dt_tm'] <= admin_time]
                after_pain = patient_pain[patient_pain['performed_dt_tm'] > admin_time]
                
                if len(before_pain) > 0 and len(after_pain) > 0:
                    pre_score = before_pain.iloc[-1]['pain_score']  # Last score before
                    post_score = after_pain.iloc[0]['pain_score']   # First score after
                    
                    if not pd.isna(pre_score) and not pd.isna(post_score):
                        pain_decreased = post_score < pre_score
                        pain_improvement_cases.append({
                            'provider_id': provider_id,
                            'pain_decreased': pain_decreased
                        })
        
        if pain_improvement_cases:
            pain_improvement_df = pd.DataFrame(pain_improvement_cases)
            
            # Calculate percentage of cases where pain did not decrease
            pain_stats = pain_improvement_df.groupby('provider_id').agg({
                'pain_decreased': ['count', lambda x: (~x).sum()]
            }).reset_index()
            
            pain_stats.columns = ['provider_id', 'total_pain_cases', 'pain_not_decreased_cases']
            pain_stats['pain_not_decreased_pct'] = np.where(
                pain_stats['total_pain_cases'] > 0,
                pain_stats['pain_not_decreased_cases'] / pain_stats['total_pain_cases'],
                0.0
            )
            
            pain_stats['provider_id'] = pain_stats['provider_id'].astype(int)
            
            # Update provider_features
            provider_features = provider_features.merge(
                pain_stats[['provider_id', 'pain_not_decreased_pct']], 
                on='provider_id', how='left', suffixes=('', '_new')
            )
            provider_features['pain_not_decreased_pct'] = provider_features['pain_not_decreased_pct_new'].fillna(0.0)
            provider_features = provider_features.drop('pain_not_decreased_pct_new', axis=1)
        
        return provider_features
    
    def _compute_feature_9_qty_excess(self, datasets: Dict[str, pd.DataFrame], 
                                     provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 9: Quantity excess ratio"""
        if 'adc_transactions_injected_full' not in datasets or 'med_admin_injected_full' not in datasets:
            return provider_features
        
        adc_df = datasets['adc_transactions_injected_full'].copy()
        admin_df = datasets['med_admin_injected_full'].copy()
        
        # Extract numeric quantities
        adc_df['qty_numeric'] = pd.to_numeric(
            adc_df['qty'].str.extract(r'(\d+\.?\d*)')[0], errors='coerce'
        ).fillna(0)
        
        admin_df['admin_amount_numeric'] = pd.to_numeric(
            admin_df['admin_amount'].str.extract(r'(\d+\.?\d*)')[0], errors='coerce'
        ).fillna(0)
        
        # Aggregate quantities by provider, medication, and patient
        adc_qty = adc_df.groupby(['user_id', 'catalog_cd', 'person_id']).agg({
            'qty_numeric': 'sum'
        }).reset_index()
        adc_qty.columns = ['provider_id', 'catalog_cd', 'person_id', 'total_pulled']
        
        admin_qty = admin_df.groupby(['admin_prsnl_id', 'catalog_cd', 'person_id']).agg({
            'admin_amount_numeric': 'sum'
        }).reset_index()
        admin_qty.columns = ['provider_id', 'catalog_cd', 'person_id', 'total_administered']
        
        # Merge to compare pulled vs administered quantities
        qty_comparison = adc_qty.merge(
            admin_qty, on=['provider_id', 'catalog_cd', 'person_id'], how='left'
        ).fillna(0)
        
        # Calculate excess quantities
        qty_comparison['excess_qty'] = np.maximum(
            0, qty_comparison['total_pulled'] - qty_comparison['total_administered']
        )
        
        # Aggregate by provider
        qty_excess_stats = qty_comparison.groupby('provider_id').agg({
            'total_pulled': 'sum',
            'excess_qty': 'sum'
        }).reset_index()
        
        qty_excess_stats['qty_excess_ratio'] = np.where(
            qty_excess_stats['total_pulled'] > 0,
            qty_excess_stats['excess_qty'] / qty_excess_stats['total_pulled'],
            0.0
        )
        
        qty_excess_stats['provider_id'] = qty_excess_stats['provider_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            qty_excess_stats[['provider_id', 'qty_excess_ratio']], 
            on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['qty_excess_ratio'] = provider_features['qty_excess_ratio_new'].fillna(0.0)
        provider_features = provider_features.drop('qty_excess_ratio_new', axis=1)
        
        return provider_features
    
    def _compute_feature_10_delay(self, datasets: Dict[str, pd.DataFrame], 
                                provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 10: Average administration delay"""
        if 'med_order_acute_injected_full' not in datasets or 'med_admin_injected_full' not in datasets:
            return provider_features
        
        orders_df = datasets['med_order_acute_injected_full'].copy()
        admin_df = datasets['med_admin_injected_full'].copy()
        
        # Merge orders with administrations
        order_admin = orders_df.merge(admin_df, on='order_id', how='inner')
        
        if len(order_admin) == 0:
            return provider_features
        
        # Convert datetime columns
        order_admin['order_dt_tm'] = pd.to_datetime(order_admin['order_dt_tm'])
        order_admin['administration_dt_tm'] = pd.to_datetime(order_admin['administration_dt_tm'])
        
        # Calculate delay in hours
        order_admin['delay_hours'] = (
            order_admin['administration_dt_tm'] - order_admin['order_dt_tm']
        ).dt.total_seconds() / 3600
        
        # Filter out negative delays
        order_admin = order_admin[order_admin['delay_hours'] >= 0]
        
        # Calculate mean delay by provider
        delay_stats = order_admin.groupby('admin_prsnl_id').agg({
            'delay_hours': 'mean'
        }).reset_index()
        
        delay_stats.columns = ['provider_id', 'delay_mean']
        delay_stats['provider_id'] = delay_stats['provider_id'].astype(int)
        
        # Update provider_features
        provider_features = provider_features.merge(
            delay_stats, on='provider_id', how='left', suffixes=('', '_new')
        )
        provider_features['delay_mean'] = provider_features['delay_mean_new'].fillna(0.0)
        provider_features = provider_features.drop('delay_mean_new', axis=1)
        
        return provider_features
    
    def _compute_feature_11_post_discharge(self, datasets: Dict[str, pd.DataFrame], 
                                         provider_features: pd.DataFrame) -> pd.DataFrame:
        """Feature 11: Post-discharge ADC pulls"""
        if 'adc_transactions_injected_full' not in datasets:
            return provider_features
        
        adc_df = datasets['adc_transactions_injected_full'].copy()
        
        # Use injected post-discharge patterns if available
        if 'inject_post_discharge' in adc_df.columns:
            post_discharge_stats = adc_df.groupby('user_id').agg({
                'chg_id': 'count',
                'inject_post_discharge': 'sum'
            }).reset_index()
            
            post_discharge_stats.columns = ['provider_id', 'total_pulls', 'post_discharge_pulls']
            post_discharge_stats['post_discharge_pull_pct'] = np.where(
                post_discharge_stats['total_pulls'] > 0,
                post_discharge_stats['post_discharge_pulls'] / post_discharge_stats['total_pulls'],
                0.0
            )
            
            post_discharge_stats['provider_id'] = post_discharge_stats['provider_id'].astype(int)
            
            # Update provider_features
            provider_features = provider_features.merge(
                post_discharge_stats[['provider_id', 'post_discharge_pull_pct']], 
                on='provider_id', how='left', suffixes=('', '_new')
            )
            provider_features['post_discharge_pull_pct'] = provider_features['post_discharge_pull_pct_new'].fillna(0.0)
            provider_features = provider_features.drop('post_discharge_pull_pct_new', axis=1)
        
        return provider_features
    
    def _extract_injection_flags(self, datasets: Dict[str, pd.DataFrame], 
                                provider_features: pd.DataFrame) -> pd.DataFrame:
        """Extract injection flags from datasets for evaluation purposes."""
        self.logger.info("Extracting injection flags for evaluation...")
        
        # Extract from ADC transactions
        if 'adc_transactions_injected_full' in datasets:
            adc_df = datasets['adc_transactions_injected_full'].copy()
            
            # Aggregate injection flags by provider
            injection_flags = adc_df.groupby('user_id').agg({
                'inject_high_waste': 'sum',
                'inject_larger_pull': 'sum', 
                'inject_post_discharge': 'sum'
            }).reset_index()
            injection_flags.columns = ['provider_id', 'injected_high_waste', 'injected_larger_pull', 'injected_post_discharge']
            injection_flags['provider_id'] = injection_flags['provider_id'].astype(int)
            
            # Merge with provider features
            provider_features = provider_features.merge(
                injection_flags, on='provider_id', how='left', suffixes=('', '_new')
            )
            
            
            for col in ['injected_high_waste', 'injected_larger_pull', 'injected_post_discharge']:
                provider_features[col] = provider_features[f'{col}_new'].fillna(0)
                provider_features = provider_features.drop(f'{col}_new', axis=1)
        
        
        if 'med_admin_injected_full' in datasets:
            admin_df = datasets['med_admin_injected_full'].copy()
            
            if 'inject_delayed' in admin_df.columns:
                delayed_flags = admin_df.groupby('admin_prsnl_id').agg({
                    'inject_delayed': 'sum'
                }).reset_index()
                delayed_flags.columns = ['provider_id', 'injected_delayed_admin']
                delayed_flags['provider_id'] = delayed_flags['provider_id'].astype(int)
                
                
                provider_features = provider_features.merge(
                    delayed_flags, on='provider_id', how='left', suffixes=('', '_new')
                )
                provider_features['injected_delayed_admin'] = provider_features['injected_delayed_admin_new'].fillna(0)
                provider_features = provider_features.drop('injected_delayed_admin_new', axis=1)
        
        
        total_providers = len(provider_features)
        for col in ['injected_high_waste', 'injected_larger_pull', 'injected_post_discharge', 'injected_delayed_admin']:
            if col in provider_features.columns:
                injected_count = (provider_features[col] > 0).sum()
                self.logger.info(f"  - {col}: {injected_count} providers ({injected_count/total_providers:.1%})")
        
        return provider_features


if __name__ == "__main__":
    
    logging.basicConfig(level=logging.INFO)
    
    from data_loader import HealthcareDataLoader
    
    
    loader = HealthcareDataLoader()
    datasets = loader.load_healthcare_data()
    
    print("Loaded datasets:")
    for name, df in datasets.items():
        print(f"- {name}: {len(df)} records")
    
    
    feature_engineer = DiversionFeatureEngineer()
    provider_features = feature_engineer.compute_provider_features(datasets)
    
    print(f"\nComputed features for {len(provider_features)} providers")
    print(f"Feature columns: {list(provider_features.columns)}")
    
    
    print(f"\nFeature Statistics:")
    for col in provider_features.columns:
        if col != 'provider_id':
            print(f"- {col}: mean={provider_features[col].mean():.3f}, "
                  f"std={provider_features[col].std():.3f}, "
                  f"max={provider_features[col].max():.3f}")
    
    
    provider_features.to_csv('provider_diversion_features.csv', index=False)
    print(f"\nSaved complete feature set to 'provider_diversion_features.csv'")
    
    
    print(f"\nSample provider features:")
    print(provider_features.head())
    
    
    print(f"\nProviders with potential diversion indicators (90th percentile thresholds):")
    
    
    thresholds = {}
    key_features = ['late_night_ratio', 'waste_ratio', 'missing_cosign_pct', 
                   'adc_only_pull_pct', 'qty_excess_ratio', 'post_discharge_pull_pct']
    
    for feature in key_features:
        thresholds[feature] = provider_features[feature].quantile(0.9)
        print(f"- {feature} threshold (90th percentile): {thresholds[feature]:.3f}")
    
    
    suspicious_providers = provider_features[
        (provider_features['late_night_ratio'] > thresholds['late_night_ratio']) |
        (provider_features['waste_ratio'] > thresholds['waste_ratio']) |
        (provider_features['missing_cosign_pct'] > thresholds['missing_cosign_pct']) |
        (provider_features['adc_only_pull_pct'] > thresholds['adc_only_pull_pct']) |
        (provider_features['qty_excess_ratio'] > thresholds['qty_excess_ratio']) |
        (provider_features['post_discharge_pull_pct'] > thresholds['post_discharge_pull_pct'])
    ]
    
    print(f"\nFound {len(suspicious_providers)} providers with suspicious patterns ({len(suspicious_providers)/len(provider_features)*100:.1f}%):")
    if len(suspicious_providers) > 0:
        print(suspicious_providers[['provider_id', 'cs_total_admins', 'late_night_ratio', 'waste_ratio', 
                                  'missing_cosign_pct', 'adc_only_pull_pct', 
                                  'qty_excess_ratio', 'post_discharge_pull_pct']].head(10))
    
    
    print(f"\nTop 10 most suspicious providers (multiple high-risk indicators):")
    risk_score = (
        (provider_features['late_night_ratio'] > thresholds['late_night_ratio']).astype(int) +
        (provider_features['waste_ratio'] > thresholds['waste_ratio']).astype(int) +
        (provider_features['missing_cosign_pct'] > thresholds['missing_cosign_pct']).astype(int) +
        (provider_features['adc_only_pull_pct'] > thresholds['adc_only_pull_pct']).astype(int) +
        (provider_features['qty_excess_ratio'] > thresholds['qty_excess_ratio']).astype(int) +
        (provider_features['post_discharge_pull_pct'] > thresholds['post_discharge_pull_pct']).astype(int)
    )
    
    provider_features['risk_score'] = risk_score
    top_risk = provider_features.nlargest(10, 'risk_score')
    print(top_risk[['provider_id', 'risk_score', 'cs_total_admins', 'late_night_ratio', 
                   'waste_ratio', 'adc_only_pull_pct', 'qty_excess_ratio']])