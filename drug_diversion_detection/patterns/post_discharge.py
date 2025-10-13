"""
Post Discharge pattern detector.

Detects medication administration after patient discharge.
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


class PostDischargeDetector(PatternDetector):
    """
    Detects medication administration after patient discharge.
    Uses notebook-optimized logic with temporal encounter analysis.
    """
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize with notebook-optimized parameters."""
        super().__init__("PostDischargeDetector", config)
        # Notebook-optimized: Any post-discharge administration is flagged (binary pattern)
        self.percentile_threshold = self.config.get('post_discharge_percentile', 95)
        self.grace_period_hours = self.config.get('grace_period_hours', 1)  # 1-hour grace period for system delays
        
    def detect_pattern(self, data: Dict[str, pd.DataFrame], 
                      controlled_substances: Set[str]) -> pd.DataFrame:
        logger.info(f"Running {self.name} pattern detection")
        
        if 'med_admin' not in data or 'encounters' not in data:
            logger.warning("Encounter data not available for post-discharge detection")
            return pd.DataFrame(columns=['provider_id', 'post_discharge_admin', 
                                       'post_discharge_flag'])
        
        med_admin_df = data['med_admin'].copy()
        encounters_df = data['encounters'].copy()
        
        cs_admin = med_admin_df[med_admin_df['catalog_cd'].isin(controlled_substances)]
        
        if cs_admin.empty:
            return pd.DataFrame(columns=['provider_id', 'post_discharge_admin', 
                                       'post_discharge_flag'])
        
        # Match administrations with encounter discharge times
        post_discharge_admin = self._identify_post_discharge_admin(cs_admin, encounters_df)
        
        # Calculate provider metrics
        provider_metrics = self._calculate_provider_metrics(post_discharge_admin)
        
        self.results = {
            'total_providers': len(provider_metrics),
            'flagged_providers': provider_metrics['post_discharge_flag'].sum()
        }
        
        return provider_metrics
    
    def _identify_post_discharge_admin(self, admin_df: pd.DataFrame, 
                                      encounters_df: pd.DataFrame) -> pd.DataFrame:
        """
        Identify administrations after patient discharge with notebook-optimized logic.
        Includes grace period for system delays.
        """
        admin_df['admin_datetime'] = pd.to_datetime(admin_df['administration_dt_tm'])
        encounters_df['discharge_datetime'] = pd.to_datetime(encounters_df.get('discharge_dt_tm'))
        
        # Merge with encounter data - use the correct column name
        encounter_id_col = 'encounter_id' if 'encounter_id' in encounters_df.columns else 'encntr_id'
        
        if encounter_id_col not in admin_df.columns:
            # Try alternative column names
            if 'encntr_id' in admin_df.columns:
                encounter_id_col = 'encntr_id'
            elif 'encounter_id' in admin_df.columns:
                encounter_id_col = 'encounter_id'
            else:
                logger.warning("No encounter ID column found in administration data")
                return pd.DataFrame()
        
        merged = admin_df.merge(
            encounters_df[[encounter_id_col, 'discharge_datetime']], 
            on=encounter_id_col, 
            how='left'
        )
        
        # NOTEBOOK LOGIC: Include grace period for system delays
        grace_period = pd.Timedelta(hours=self.grace_period_hours)
        
        # Identify post-discharge administrations (after grace period)
        merged['is_post_discharge'] = (
            merged['discharge_datetime'].notna() &
            (merged['admin_datetime'] > merged['discharge_datetime'] + grace_period)
        )
        
        logger.info(f"Found {merged['is_post_discharge'].sum()} post-discharge administrations (after {self.grace_period_hours}h grace period)")
        
        return merged[merged['is_post_discharge']]
    
    def _calculate_provider_metrics(self, post_discharge_admin: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate provider-level post-discharge metrics with notebook-optimized logic.
        Any post-discharge administration is a serious violation.
        """
        if post_discharge_admin.empty:
            logger.info("No post-discharge administrations found")
            return pd.DataFrame(columns=['provider_id', 'post_discharge_admin', 'post_discharge_flag'])
        
        provider_stats = post_discharge_admin.groupby('admin_prsnl_id').size().reset_index(name='post_discharge_admin')
        provider_stats.rename(columns={'admin_prsnl_id': 'provider_id'}, inplace=True)
        
        # NOTEBOOK LOGIC: Any post-discharge administration is flagged (binary pattern)
        # This is a serious compliance violation - no statistical threshold needed
        provider_stats['post_discharge_flag'] = (provider_stats['post_discharge_admin'] > 0).astype(int)
        
        logger.info(f"Flagged {provider_stats['post_discharge_flag'].sum()} providers for post-discharge administration")
        
        return provider_stats

# ============================================================================
# STANDALONE EXECUTION - Run this file directly to test Post Discharge Detection
# ============================================================================

if __name__ == "__main__":
    """
    Standalone execution to test PostDischargeDetector.
    Run: python drug_diversion_detection/patterns/post_discharge.py
    """
    import sys
    import os
    
    # Add parent directories to path for imports
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(os.path.dirname(current_dir))
    sys.path.insert(0, parent_dir)
    
    from drug_diversion_detection.data import DataLoader
    
    print("=" * 70)
    print("🏥 POST DISCHARGE DETECTOR - NOTEBOOK OPTIMIZED")
    print("=" * 70)
    
    try:
        # 1. Create detector
        print("1. Creating PostDischargeDetector with notebook-optimized parameters...")
        detector = PostDischargeDetector()
        print(f"   ✓ Using {detector.grace_period_hours}-hour grace period for system delays")
        print(f"   ✓ Any post-discharge administration is flagged (binary pattern)")
        
        # 2. Load data
        print("\n2. Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        controlled_substances = data_loader.get_controlled_substances()
        
        print(f"   ✓ Loaded {len(data)} data tables")
        print(f"   ✓ Found {len(controlled_substances)} controlled substances")
        
        # 3. Check required data
        print("\n   📊 Checking required data:")
        if 'med_admin' in data:
            print(f"     ✓ Med admin: {len(data['med_admin'])} records")
        else:
            print("     ❌ Med admin: Missing")
            
        if 'encounters' in data:
            print(f"     ✓ Encounters: {len(data['encounters'])} records")
        else:
            print("     ❌ Encounters: Missing")
        
        # 4. Run detection
        print("\n3. Running Post Discharge detection...")
        results = detector.detect_pattern(data, controlled_substances)
        
        if results.empty:
            print("   ❌ No results generated")
            exit(1)
        
        # 5. Analyze results
        print(f"\n" + "=" * 70)
        print("🏥 POST DISCHARGE DETECTION RESULTS")
        print("=" * 70)
        
        total_providers = len(results)
        flagged_providers = results['post_discharge_flag'].sum()
        
        print(f"\nSummary:")
        print(f"  Total providers analyzed: {total_providers}")
        print(f"  Providers flagged: {flagged_providers}")
        print(f"  Flag rate: {flagged_providers/total_providers*100:.1f}%")
        
        # 6. Show flagged providers
        if flagged_providers > 0:
            print(f"\n🚨 FLAGGED PROVIDERS:")
            print("-" * 60)
            
            flagged = results[results['post_discharge_flag'] == 1].sort_values('post_discharge_admin', ascending=False)
            
            print(f"{'Provider ID':<12} {'Post-Discharge Admin':<20}")
            print("-" * 60)
            
            for _, row in flagged.iterrows():
                provider_id = row['provider_id']
                post_discharge_admin = row['post_discharge_admin']
                
                print(f"{provider_id:<12} {post_discharge_admin:<20}")
                
            print(f"\n⚠️  CRITICAL: These providers administered controlled substances after patient discharge!")
            print("   → This is a serious compliance violation")
            print("   → Requires immediate investigation")
        else:
            print("\n✅ No providers flagged for post-discharge administration")
        
        # 7. Save results
        print(f"\n" + "=" * 70)
        print("💾 SAVING RESULTS")
        print("=" * 70)
        
        os.makedirs("results", exist_ok=True)
        output_file = "results/post_discharge_detection_results.csv"
        results.to_csv(output_file, index=False)
        print(f"✓ Results saved to: {output_file}")
        
        print(f"\n✅ Post Discharge detection completed!")
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()