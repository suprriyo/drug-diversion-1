"""
No Admin 60min pattern detector.

"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Set

try:
    from .base import PatternDetector
except ImportError:
    import sys, os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    from drug_diversion_detection.patterns.base import PatternDetector

logger = logging.getLogger(__name__)


class NoAdmin60MinDetector(PatternDetector):
   
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("NoAdmin60MinDetector", config)
        self.percentile_threshold = self.config.get('no_admin_60min_percentile', 95)
        self.time_window_minutes = self.config.get('time_window_minutes', 60)
        self.min_delayed_events = self.config.get('min_delayed_events', 3)

    def detect_pattern(self, data: Dict[str, pd.DataFrame], controlled_substances: Set[str]) -> pd.DataFrame:
        logger.info(f"Running {self.name} pattern detection")

        if 'adc_transactions' not in data or 'med_admin' not in data:
            raise ValueError("Both ADC and med admin data required")

        adc_df = data['adc_transactions'].copy()   # load adc_df table
        med_admin_df = data['med_admin'].copy()    # load med_admin table

        
        adc_df = adc_df[adc_df['catalog_cd'].isin(controlled_substances)]
        med_admin_df = med_admin_df[med_admin_df['catalog_cd'].isin(controlled_substances)]

        if adc_df.empty or med_admin_df.empty:
            logger.warning("No controlled substance data available for temporal matching.")
            return pd.DataFrame(columns=['provider_id', 'total_adc_pulls', 'delayed_admin_count', 
                                         'delayed_admin_pct', 'no_admin_60min_flag'])

        logger.info(f"ADC records before parsing: {len(adc_df)}, Admin records: {len(med_admin_df)}")

        
        adc_df['xact_dati'] = pd.to_datetime(adc_df['xact_dati'], errors='coerce')
        med_admin_df['administration_dt_tm'] = pd.to_datetime(med_admin_df['administration_dt_tm'], errors='coerce')

        adc_df = adc_df[adc_df['order_id'].notna() & adc_df['xact_dati'].notna()].reset_index(drop=True)
        med_admin_df = med_admin_df[med_admin_df['order_id'].notna() & med_admin_df['administration_dt_tm'].notna()]

        adc_df['adc_idx'] = adc_df.index

        
        merged = adc_df.merge(med_admin_df[['order_id', 'administration_dt_tm']], on='order_id', how='left')
        merged['delta_min'] = (merged['administration_dt_tm'] - merged['xact_dati']).dt.total_seconds() / 60

        
        merged_after = merged[merged['delta_min'].notna() & (merged['delta_min'] >= 0)].copy()

        
        if not merged_after.empty:
            idx_min = merged_after.groupby('adc_idx')['delta_min'].idxmin()
            first_admin = merged_after.loc[idx_min, ['adc_idx', 'user_id', 'order_id', 'xact_dati', 'administration_dt_tm', 'delta_min']]
            first_admin.rename(columns={
                'xact_dati': 'adc_time',
                'administration_dt_tm': 'next_admin_time',
                'delta_min': 'delay_minutes'
            }, inplace=True)
        else:
            first_admin = pd.DataFrame(columns=['adc_idx', 'user_id', 'order_id', 'adc_time', 'next_admin_time', 'delay_minutes'])

        
        no_admin_adc = adc_df[~adc_df['adc_idx'].isin(first_admin['adc_idx'])].copy()
        if not no_admin_adc.empty:
            no_admin_adc = no_admin_adc.assign(next_admin_time=None, delay_minutes=None, no_admin_within_60=1)

        
        if not first_admin.empty:
            first_admin['no_admin_within_60'] = (first_admin['delay_minutes'] > 60).astype(int)
            
            # Prepare DataFrames for concatenation
            first_admin_subset = first_admin[['user_id', 'order_id', 'adc_time', 'next_admin_time', 'delay_minutes', 'no_admin_within_60']]
            no_admin_subset = no_admin_adc[['user_id', 'order_id', 'xact_dati', 'next_admin_time', 'delay_minutes', 'no_admin_within_60']].rename(columns={'xact_dati': 'adc_time'})
            
            # Only concatenate if we have data to concatenate
            if not no_admin_subset.empty:
                delay_df = pd.concat([first_admin_subset, no_admin_subset], ignore_index=True, sort=False)
            else:
                delay_df = first_admin_subset
        else:
            if not no_admin_adc.empty:
                delay_df = no_admin_adc.rename(columns={'xact_dati': 'adc_time'})
            else:
                # Create empty DataFrame with required columns
                delay_df = pd.DataFrame(columns=['user_id', 'order_id', 'adc_time', 'next_admin_time', 'delay_minutes', 'no_admin_within_60'])

        logger.info(f"Total ADC pulls analyzed: {len(delay_df)}")
        logger.info(f"ADC pulls WITHOUT admin within 60 minutes: {delay_df['no_admin_within_60'].sum()}")

        
        provider_total_pulls = delay_df.groupby('user_id').size()
        provider_no_admin_60 = delay_df[delay_df['no_admin_within_60'] == 1].groupby('user_id').size()

        provider_no_admin_60_pct = (provider_no_admin_60 / provider_total_pulls * 100).fillna(0)
        p95_no_admin_60 = np.percentile(provider_no_admin_60_pct[provider_no_admin_60_pct > 0], 95) if len(provider_no_admin_60_pct) > 0 else 0

        logger.info(f"95th percentile threshold (no admin within 60min): {p95_no_admin_60:.2f}%")

        
        provider_metrics = pd.DataFrame({
            'provider_id': provider_total_pulls.index,
            'total_adc_pulls': provider_total_pulls.values,
            'delayed_admin_count': provider_no_admin_60.reindex(provider_total_pulls.index, fill_value=0).values
        })
        provider_metrics['delayed_admin_pct'] = (provider_metrics['delayed_admin_count'] / provider_metrics['total_adc_pulls']) * 100
        provider_metrics['no_admin_60min_flag'] = (provider_metrics['delayed_admin_pct'] > p95_no_admin_60).astype(int)
        provider_metrics['pct_threshold'] = p95_no_admin_60

        self.results = {
            'total_providers': len(provider_metrics),
            'flagged_providers': provider_metrics['no_admin_60min_flag'].sum(),
            'total_delayed_admin': provider_metrics['delayed_admin_count'].sum(),
            'p95_threshold': p95_no_admin_60
        }

        return provider_metrics




if __name__ == "__main__":
    import os, sys
    from drug_diversion_detection.data import DataLoader

    print("=" * 80)
    print(" PATTERN 10: NO ADMIN WITHIN 60 MINUTES - STANDALONE")
    print("=" * 80)

    detector = NoAdmin60MinDetector()
    data_loader = DataLoader("output")
    data = data_loader.load_data()
    controlled_substances = data_loader.get_controlled_substances()

    print(f"Loaded ADC: {len(data['adc_transactions'])}, Admin: {len(data['med_admin'])}, CS meds: {len(controlled_substances)}")

    results = detector.detect_pattern(data, controlled_substances)

    if results.empty:
        print(" No results generated")
        sys.exit(1)

    flagged = results[results['no_admin_60min_flag'] == 1]
    print(f"\nProviders flagged (>95th percentile): {len(flagged)} / {len(results)}")
    print(f"95th percentile threshold: {results['pct_threshold'].iloc[0]:.2f}%")

    if not flagged.empty:
        print("\nFlagged Providers:")
        for _, row in flagged.iterrows():
            print(f"  Provider {row['provider_id']}: {row['delayed_admin_count']} delayed / {row['total_adc_pulls']} pulls ({row['delayed_admin_pct']:.2f}%)")

    os.makedirs("results", exist_ok=True)
    output_file = "results/no_admin_60min_detection_results.csv"
    results.to_csv(output_file, index=False)
    print(f"\nResults saved to: {output_file}")
