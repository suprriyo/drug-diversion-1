"""
Late night activity pattern detector.

Detects providers with unusually high percentage of late-night activity (10PM-7AM).
"""

import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Set
try:
    from .base import PatternDetector
except ImportError:
    
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    from drug_diversion_detection.patterns.base import PatternDetector

logger = logging.getLogger(__name__)


class LateNightActivityDetector(PatternDetector):    # designed to flag providers who have unusually high late night activity
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("LateNightActivityDetector", config)
        
        self.percentile_threshold = self.config.get('late_night_percentile', 98)
        self.late_night_start = 22  # 10 PM
        self.late_night_end = 7     # 7 AM
    
    def detect_pattern(self, data: Dict[str, pd.DataFrame], 
                       controlled_substances: Set[str]) -> pd.DataFrame:
        logger.info(f"Running {self.name} pattern detection")
        
        adc_df = data.get('adc_transactions', pd.DataFrame())
        med_admin_df = data.get('med_admin', pd.DataFrame())
        
        if adc_df.empty and med_admin_df.empty:
            raise ValueError("Either ADC transactions or med admin data required for late night detection")
        
        
        adc_df = adc_df[adc_df['catalog_cd'].isin(controlled_substances)].copy() if not adc_df.empty else pd.DataFrame()  # keeps only ontrolled substance from datasets
        med_admin_df = med_admin_df[med_admin_df['catalog_cd'].isin(controlled_substances)].copy() if not med_admin_df.empty else pd.DataFrame()
        
        
        if not adc_df.empty:
            adc_df['xact_dati'] = pd.to_datetime(adc_df['xact_dati'])
            adc_df['hour'] = adc_df['xact_dati'].dt.hour
            adc_df['is_late_night'] = adc_df['hour'].apply(lambda x: 1 if (x >= self.late_night_start or x < self.late_night_end) else 0)
        if not med_admin_df.empty:
            med_admin_df['administration_dt_tm'] = pd.to_datetime(med_admin_df['administration_dt_tm'])
            med_admin_df['hour'] = med_admin_df['administration_dt_tm'].dt.hour
            med_admin_df['is_late_night'] = med_admin_df['hour'].apply(lambda x: 1 if (x >= self.late_night_start or x < self.late_night_end) else 0)
        
        
        adc_ratio = {}
        if not adc_df.empty:
            adc_total = adc_df.groupby('user_id').size()
            adc_late = adc_df[adc_df['is_late_night'] == 1].groupby('user_id').size()
            adc_ratio = (adc_late / adc_total).fillna(0).to_dict()
        
        admin_ratio = {}
        if not med_admin_df.empty:
            admin_total = med_admin_df.groupby('admin_prsnl_id').size()
            admin_late = med_admin_df[med_admin_df['is_late_night'] == 1].groupby('admin_prsnl_id').size()
            admin_ratio = (admin_late / admin_total).fillna(0).to_dict()
        
        
        all_providers = set(adc_ratio.keys()) | set(admin_ratio.keys())
        provider_stats = []
        for pid in all_providers:
            ratios = []
            if pid in adc_ratio and adc_ratio[pid] > 0:
                ratios.append(adc_ratio[pid])
            if pid in admin_ratio and admin_ratio[pid] > 0:
                ratios.append(admin_ratio[pid])
            combined_ratio = np.mean(ratios) if ratios else 0.0
            provider_stats.append({'provider_id': pid, 'late_night_ratio': combined_ratio})   # columns provider_id and late_night_ratio
        
        provider_df = pd.DataFrame(provider_stats)
        
        
        ratio_values = [v for v in provider_df['late_night_ratio'] if v > 0]
        if ratio_values:
            mean_ratio = np.mean(ratio_values)
            p95 = np.percentile(ratio_values, 95)
            p98 = np.percentile(ratio_values, 98)
        else:
            mean_ratio = p95 = p98 = 0.0
        
        logger.info(f"Late Night Activity Statistics: Mean={mean_ratio:.2%}, 95th percentile={p95:.2%}, 98th percentile={p98:.2%}")
        
        # Flag providers above 98th percentile
        provider_df['late_night_flag'] = (provider_df['late_night_ratio'] > p98).astype(int)  # provider is flagged if their late night ratio exceeds the 98th percentile
        provider_df['ratio_threshold'] = p98
        
        self.results = {
            'total_providers': len(provider_df),
            'flagged_providers': provider_df['late_night_flag'].sum(),
            'threshold_ratio': p98,
            'mean_late_night_ratio': mean_ratio,
            'p95_late_night_ratio': p95
        }
        
        logger.info(f"{self.name} completed: {self.results['flagged_providers']} providers flagged")
        
        return provider_df


if __name__ == "__main__":
    import os
    from drug_diversion_detection.data import DataLoader

    print("=" * 70)
    print(" LATE NIGHT ACTIVITY DETECTOR ")
    print("=" * 70)

    try:
        detector = LateNightActivityDetector()
        print(f"Using 98th percentile threshold (notebook-optimized)")
        print(f"Late night hours: {detector.late_night_start}:00 PM - {detector.late_night_end}:00 AM")

        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()

        results = detector.detect_pattern(data, controlled_substances)

        if results.empty:
            print("No results generated")
            exit(1)

        total_providers = len(results)
        flagged_providers = results['late_night_flag'].sum()
        print(f"\nSummary:")
        print(f"  Total providers analyzed: {total_providers}")
        print(f"  Providers flagged for late night activity: {flagged_providers}")
        print(f"  Percentage flagged: {flagged_providers/total_providers*100:.1f}%")

        output_file = "results/late_night_detection_results.csv"
        os.makedirs("results", exist_ok=True)
        results.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")

    except Exception as e:
        print(f"Error during late night detection: {str(e)}")
        import traceback
        traceback.print_exc()
