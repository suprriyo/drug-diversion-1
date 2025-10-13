
import os
import sys
import pandas as pd
import logging
import numpy as np
from typing import Dict, Set
try:
    from .base import PatternDetector
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    from drug_diversion_detection.patterns.base import PatternDetector

logger = logging.getLogger(__name__)


class HighVolumeDetector(PatternDetector):
   

    def __init__(self, config: Dict = None):
        super().__init__("HighVolumeDetector", config)
        
        self.overall_percentile = self.config.get('overall_percentile', 98)   # Flag providers whose total controlled substance count is above the 98th percentile (top 2%) of all providers
        self.zscore_threshold = self.config.get('zscore_threshold', 2.75)     # Anyone more than 2.75 standard deviations above the mean count is considered abnorma
        self.role_percentile = self.config.get('role_percentile', 98)         # 

    def detect_pattern(self, data: Dict[str, pd.DataFrame], controlled_substances: Set[str]) -> pd.DataFrame:
        
        logger.info("Running HighVolumeDetector with notebook-optimized logic")

        
        all_providers = set()
        
        
        cs_counts_by_provider = {}

        # From ADC transactions
        if 'adc_transactions' in data:
            adc_df = data['adc_transactions']
            if 'user_id' in adc_df.columns and 'catalog_cd' in adc_df.columns:
                cs_adc = adc_df[adc_df['catalog_cd'].isin(controlled_substances)]
                for provider_id, count in cs_adc['user_id'].value_counts().items():
                    if pd.notna(provider_id):
                        all_providers.add(int(provider_id))
                        cs_counts_by_provider[int(provider_id)] = cs_counts_by_provider.get(int(provider_id), 0) + count

        # From med admin
        if 'med_admin' in data:
            med_admin_df = data['med_admin']
            if 'admin_prsnl_id' in med_admin_df.columns and 'catalog_cd' in med_admin_df.columns:
                cs_admin = med_admin_df[med_admin_df['catalog_cd'].isin(controlled_substances)]
                for provider_id, count in cs_admin['admin_prsnl_id'].value_counts().items():
                    if pd.notna(provider_id):
                        all_providers.add(int(provider_id))
                        cs_counts_by_provider[int(provider_id)] = cs_counts_by_provider.get(int(provider_id), 0) + count

        
        if 'iv_infusion_injected' in data:
            iv_df = data['iv_infusion_injected']
            if 'admin_prsnl_id' in iv_df.columns and 'catalog_cd' in iv_df.columns:
                cs_iv = iv_df[iv_df['catalog_cd'].isin(controlled_substances)]
                for provider_id, count in cs_iv['admin_prsnl_id'].value_counts().items():
                    if pd.notna(provider_id):
                        all_providers.add(int(provider_id))
                        cs_counts_by_provider[int(provider_id)] = cs_counts_by_provider.get(int(provider_id), 0) + count

        if not cs_counts_by_provider:
            logger.warning("No controlled substance transactions found")
            return pd.DataFrame(columns=['provider_id', 'cs_admin_count', 'cs_admin_rate_per_day', 'cs_z_score', 'high_volume_flag'])

        
        cs_count_values = list(cs_counts_by_provider.values())  
        mean_cs = np.mean(cs_count_values)
        std_cs = np.std(cs_count_values)
        p95_cs = np.percentile(cs_count_values, 95)
        p98_cs = np.percentile(cs_count_values, 98)
        p99_cs = np.percentile(cs_count_values, 99)

        logger.info(f"CS Administration Statistics: Mean={mean_cs:.1f}, Std={std_cs:.1f}, 98th percentile={p98_cs:.1f}")

        
        provider_roles = {}
        if 'personnel' in data:
            personnel_df = data['personnel']
            if 'personnel_id' in personnel_df.columns and 'position' in personnel_df.columns:
                provider_roles = personnel_df.set_index('personnel_id')['position'].to_dict()

        
        role_cs_counts = {}
        for provider_id, count in cs_counts_by_provider.items():
            role = provider_roles.get(provider_id, 'Unknown')
            if role not in role_cs_counts:
                role_cs_counts[role] = []
            role_cs_counts[role].append(count)

        role_p98 = {}
        for role, counts in role_cs_counts.items():
            if len(counts) > 0:
                role_p98[role] = np.percentile(counts, self.role_percentile)
                print(f"Role: {role} - {self.role_percentile}th percentile CS count: {role_p98[role]:.1f}")
                logger.info(f"{role} - 98th percentile: {role_p98[role]:.1f}")

        
        days_span = 1
        if 'adc_transactions' in data:
            adc_df = data['adc_transactions']
            if 'xact_dati' in adc_df.columns:
                dates = pd.to_datetime(adc_df['xact_dati'], errors='coerce').dropna()
                if not dates.empty:
                    days_span = max((dates.max() - dates.min()).days, 1)

        
        results = []
        for provider_id in sorted(all_providers):
            cs_count = cs_counts_by_provider.get(provider_id, 0)
            z_score = (cs_count - mean_cs) / std_cs if std_cs > 0 else 0
            role = provider_roles.get(provider_id, 'Unknown')
            role_threshold = role_p98.get(role, p98_cs)
            
            
            condition_1 = (cs_count > p98_cs) or (z_score > self.zscore_threshold)
            condition_2 = cs_count > role_threshold
            
            is_flagged = condition_1 and condition_2
            
            cs_rate_per_day = cs_count / days_span if days_span > 0 else 0
            
            results.append({                            # this is save to csv
                'provider_id': provider_id,
                'cs_admin_count': cs_count,
                'cs_admin_rate_per_day': cs_rate_per_day,
                'cs_z_score': z_score,
                'high_volume_flag': int(is_flagged)
            })

        df = pd.DataFrame(results)
        
        
        flagged_count = df['high_volume_flag'].sum()
        self.results = {
            'total_providers': len(df),
            'flagged_providers': flagged_count,
            'flagged_rate': flagged_count / len(df) * 100 if len(df) > 0 else 0,
            'mean_cs': mean_cs,
            'std_cs': std_cs,
            'p95_cs': p95_cs,
            'p98_cs': p98_cs,
            'p99_cs': p99_cs,
            'role_thresholds': role_p98
        }
        
        logger.info(f"High Volume Detection: {flagged_count} providers flagged ({flagged_count/len(df)*100:.1f}%)")
        
        return df


if __name__ == "__main__":
    from drug_diversion_detection.data import DataLoader

    print("="*80)
    print(" HIGH VOLUME CONTROLLED SUBSTANCE DETECTOR - NOTEBOOK OPTIMIZED")
    print("="*80)

    try:
        print("1. Creating HighVolumeDetector with notebook-optimized parameters...")
        detector = HighVolumeDetector()
        print(f"   Using 98th percentile threshold with z-score > {detector.zscore_threshold}")
        
        print("\n2. Loading healthcare data...")
        loader = DataLoader("output")
        data = loader.load_data()
        controlled_substances = loader.get_controlled_substances()
        print(f"   Loaded {len(data)} tables with {len(controlled_substances)} controlled substances")

        print("\n3. Running high volume detection...")
        results = detector.detect_pattern(data, controlled_substances)

        if results.empty:
            print(" No providers detected.")
            exit(0)

        flagged = results[results['high_volume_flag'] == 1]
        print(f"\n RESULTS:")
        print(f"   Total providers analyzed: {len(results)}")
        print(f"   Providers flagged: {len(flagged)} ({len(flagged)/len(results)*100:.1f}%)")
        
        if len(flagged) > 0:
            print(f"\n FLAGGED PROVIDERS (Top 10 by CS count):")
            flagged_sorted = flagged.sort_values('cs_admin_count', ascending=False).head(10)
            for _, row in flagged_sorted.iterrows():
                print(f"   Provider {row['provider_id']}: {row['cs_admin_count']} CS administrations (z-score: {row['cs_z_score']:.2f})")
        
        print(f"\n STATISTICS:")
        stats = detector.results
        print(f"   Mean CS count: {stats['mean_cs']:.1f}")
        print(f"   98th percentile: {stats['p98_cs']:.1f}")
        print(f"   Standard deviation: {stats['std_cs']:.1f}")

        print(f"\n Saving results...")
        os.makedirs("results", exist_ok=True)
        output_file = "results/high_volume_detection_results.csv"
        results.to_csv(output_file, index=False)
        print(f"   Results saved to {output_file}")
        
        print(f"\n HIGH VOLUME DETECTION COMPLETED!")

    except Exception as e:
        print(f" Error: {e}")
        import traceback
        traceback.print_exc()


 