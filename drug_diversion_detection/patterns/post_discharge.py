"""
Post Discharge pattern detector.

Detects medication administration after patient discharge.
"""

import pandas as pd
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


class PostDischargeDetector(PatternDetector):
    
    def __init__(self, config: Dict[str, Any] = None):
        super().__init__("PostDischargeDetector", config)
        
        self.grace_period_hours = self.config.get('grace_period_hours', 0)
    
    def detect_pattern(self, data: Dict[str, pd.DataFrame], 
                       controlled_substances: Set[str] = None,
                       all_providers: Set[int] = None) -> pd.DataFrame:
        
        logger.info(f"Running {self.name} pattern detection")

        
        if 'med_admin' not in data or 'encounters' not in data:
            logger.warning("Required data missing: med_admin or encounters")
            return pd.DataFrame(columns=[
                'provider_id', 'post_discharge_count', 'post_discharge_pct', 'has_post_discharge'
            ])
        
        med_admin_df = data['med_admin'].copy()
        encounters_df = data['encounters'].copy()
        
        
        med_admin_df = med_admin_df.rename(columns={
            'xact_dati': 'administration_dt_tm',
            'user_id': 'admin_prsnl_id'
        }).copy()
        
        encounters_df = encounters_df.rename(columns={
            'discharge_dt_tm': 'discharge_datetime'
        }).copy()
        
        
        med_admin_df = med_admin_df[med_admin_df['administration_dt_tm'].notna()]
        encounters_df = encounters_df[encounters_df['discharge_datetime'].notna()]
        
        
        med_admin_df['administration_dt_tm'] = pd.to_datetime(med_admin_df['administration_dt_tm'], errors='coerce')
        encounters_df['discharge_datetime'] = pd.to_datetime(encounters_df['discharge_datetime'], errors='coerce')
        
        
        merged = med_admin_df.merge(
            encounters_df[['encounter_id', 'discharge_datetime']],
            on='encounter_id',
            how='left'
        )
        
        
        merged['is_post_discharge'] = merged['discharge_datetime'].notna() & (
            merged['administration_dt_tm'] > merged['discharge_datetime'] + pd.Timedelta(hours=self.grace_period_hours)
        )
        
        post_discharge_admin = merged[merged['is_post_discharge']].copy()
        
        # Provider-level aggregation
        provider_total = merged.groupby('admin_prsnl_id').size()
        provider_post_discharge = post_discharge_admin.groupby('admin_prsnl_id').size()
        provider_post_discharge_pct = (provider_post_discharge / provider_total * 100).fillna(0)
        
        
        if all_providers is None:
            all_providers = set(merged['admin_prsnl_id'].unique())
        
        results_list = []
        for provider_id in all_providers:
            post_count = provider_post_discharge.get(provider_id, 0)
            post_pct = provider_post_discharge_pct.get(provider_id, 0)
            results_list.append({
                'provider_id': provider_id,
                'post_discharge_count': post_count,
                'post_discharge_pct': post_pct,
                'has_post_discharge': int(post_count > 0)
            })
        
        provider_stats = pd.DataFrame(results_list)
        
        logger.info(f"Flagged {provider_stats['has_post_discharge'].sum()} providers for post-discharge administration")
        
        # Store results summary
        self.results = {
            'total_providers': len(provider_stats),
            'flagged_providers': provider_stats['has_post_discharge'].sum()
        }
        
        return provider_stats


if __name__ == "__main__":
    import sys, os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    
    from drug_diversion_detection.data import DataLoader
    
    print("=" * 70)
    print("POST DISCHARGE DETECTOR ")
    print("=" * 70)
    
    try:
        detector = PostDischargeDetector()
        print(f"Using {detector.grace_period_hours}-hour grace period for system delays")
        
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        
        print(f"Loaded {len(data)} data tables, {len(controlled_substances)} controlled substances")
        
        all_providers = set(data['med_admin']['user_id'].unique()) if 'user_id' in data['med_admin'].columns else set(data['med_admin']['admin_prsnl_id'].unique())
        results = detector.detect_pattern(data, controlled_substances, all_providers)
        
        if results.empty:
            print("No post-discharge results generated")
            sys.exit(1)
        
        total_providers = len(results)
        flagged_providers = results['has_post_discharge'].sum()
        
        print(f"Total providers analyzed: {total_providers}")
        print(f"Providers flagged: {flagged_providers}")
        print(f"Flag rate: {flagged_providers/total_providers*100:.1f}%")
        
        if flagged_providers > 0:
            print("\n FLAGGED PROVIDERS:")
            for _, row in results[results['has_post_discharge']==1].iterrows():
                print(f"Provider {row['provider_id']}: {row['post_discharge_count']} post-discharge administrations")
        
        os.makedirs("results", exist_ok=True)
        output_file = "results/post_discharge_detection_results.csv"
        results.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
