"""
High-sensitivity drug diversion detection pipeline.

This version is optimized to minimize false negatives by:
- Using more sensitive thresholds
- Increasing pattern weights for suspicious behaviors
- Flagging more providers for investigation
"""

import pandas as pd
import numpy as np
import logging
import sys
import os
from datetime import datetime

# Add the project directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from drug_diversion_detection.data import DataLoader
from drug_diversion_detection.feature_engineering import FeatureEngineer
from drug_diversion_detection.models import IsolationForestModel
from drug_diversion_detection.scoring import RiskScorer
from drug_diversion_detection.config import get_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Run high-sensitivity drug diversion detection pipeline."""
    
    logger.info("Starting HIGH-SENSITIVITY Drug Diversion Detection Pipeline")
    logger.info("=" * 60)
    logger.info("OPTIMIZED TO MINIMIZE FALSE NEGATIVES")
    logger.info("=" * 60)
    
    try:
        # 1. Load configuration with high-sensitivity settings
        logger.info("Loading high-sensitivity configuration...")
        config = get_config()
        
        # Override with high-sensitivity parameters
        config['model_params'] = {
            'contamination': 0.15,  # Flag 15% as anomalies (vs default 5%)
            'n_estimators': 150,    # More trees for better detection
            'random_state': 42
        }
        
        config['risk_scoring'] = {
            'model_weight': 0.3,           # Less weight on ML model
            'pattern_weight': 0.7,         # More weight on patterns
            'high_risk_percentile': 85,    # Top 15% high risk (vs 5%)
            'medium_risk_percentile': 65   # Top 35% medium risk (vs 25%)
        }
        
        # Enhanced pattern weights for maximum sensitivity
        config['pattern_weights'] = {
            'high_volume': 2.5,        # Maximum weight for volume
            'excessive_waste': 2.3,    # Very high for waste patterns
            'cancelled_order': 2.0,    # High for cancelled orders
            'adc_no_admin': 1.8,      # High for unmatched pulls
            'no_witness': 1.6,        # High for unwitnessed admin
            'dose_escalation': 1.5,    # Moderate-high for escalation
            'larger_pull': 1.4,       # Moderate-high for large pulls
            'late_night': 1.3,        # Moderate for timing
            'no_admin_60min': 1.2,    # Moderate for delays
            'pain_not_decreased': 1.1, # Low-moderate for pain
            'post_discharge': 1.0     # Baseline for post-discharge
        }
        
        logger.info("High-sensitivity parameters:")
        logger.info(f"  - ML contamination rate: {config['model_params']['contamination']:.1%}")
        logger.info(f"  - Pattern weight in scoring: {config['risk_scoring']['pattern_weight']:.1%}")
        logger.info(f"  - High risk threshold: {config['risk_scoring']['high_risk_percentile']}th percentile")
        
        # 2. Load healthcare data
        logger.info("Loading healthcare data...")
        data_loader = DataLoader("output")
        data = data_loader.load_data()
        
        if not data:
            logger.error("No data loaded. Please check data files.")
            return
        
        data_loader.validate_data()
        
        logger.info(f"Loaded {len(data)} data tables:")
        for table_name, df in data.items():
            logger.info(f"  - {table_name}: {len(df)} records")
        
        # 3. Get controlled substances list
        controlled_substances = data_loader.get_controlled_substances()
        logger.info(f"Identified {len(controlled_substances)} controlled substances")
        
        # 4. Feature engineering with enhanced sensitivity
        logger.info("Running enhanced pattern detection...")
        feature_engineer = FeatureEngineer(config)
        
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        
        if feature_matrix.empty:
            logger.error("Feature matrix is empty. Cannot proceed.")
            return
        
        logger.info(f"Created feature matrix: {len(feature_matrix)} providers, {len(feature_matrix.columns)-1} features")
        
        # 5. Normalize features
        logger.info("Normalizing features...")
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        
        # 6. Train high-sensitivity ML model
        logger.info("Training high-sensitivity ML model...")
        ml_model = IsolationForestModel(config)
        
        training_results = ml_model.train(normalized_features)
        logger.info("Model training completed:")
        logger.info(f"  - Samples: {training_results['n_samples']}")
        logger.info(f"  - Features: {training_results['n_features']}")
        logger.info(f"  - Contamination rate: {config['model_params']['contamination']:.1%}")
        
        # 7. Generate ML predictions
        logger.info("Generating ML predictions...")
        ml_predictions = ml_model.predict(normalized_features)
        
        anomaly_count = ml_predictions['is_anomaly'].sum()
        anomaly_rate = anomaly_count / len(ml_predictions) * 100
        logger.info(f"ML predictions: {anomaly_count} anomalies detected ({anomaly_rate:.1f}%)")
        
        # 8. Calculate high-sensitivity risk scores
        logger.info("Calculating high-sensitivity risk scores...")
        risk_scorer = RiskScorer(config)
        
        feature_importance = ml_model.get_feature_importance()
        risk_results = risk_scorer.calculate_risk_scores(
            ml_predictions,
            feature_matrix,
            feature_importance
        )
        
        # Display enhanced risk summary
        risk_summary = risk_scorer.get_risk_summary()
        logger.info("HIGH-SENSITIVITY Risk scoring completed:")
        logger.info(f"  - Total providers: {risk_summary['total_providers']}")
        logger.info(f"  - High risk: {risk_summary['high_risk_providers']} ({risk_summary['high_risk_providers']/risk_summary['total_providers']*100:.1f}%)")
        logger.info(f"  - Medium risk: {risk_summary['risk_level_distribution'].get('Medium', 0)} ({risk_summary['risk_level_distribution'].get('Medium', 0)/risk_summary['total_providers']*100:.1f}%)")
        logger.info(f"  - Providers flagged for investigation: {risk_summary['high_risk_providers'] + risk_summary['risk_level_distribution'].get('Medium', 0)}")
        
        # 9. Export results with high-sensitivity label
        logger.info("Exporting high-sensitivity results...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exported_files = risk_scorer.export_results(f"high_sensitivity_{timestamp}")
        
        logger.info("High-sensitivity results exported:")
        for file_type, filepath in exported_files.items():
            logger.info(f"  - {file_type}: {filepath}")
        
        # 10. Display top 15 highest risk providers (more for investigation)
        logger.info("\nTOP 15 HIGHEST RISK PROVIDERS (HIGH-SENSITIVITY):")
        logger.info("-" * 50)
        
        top_providers = risk_scorer.get_provider_rankings(top_n=15)
        
        for idx, row in top_providers.iterrows():
            provider_id = row['provider_id']
            risk_score = row['combined_risk_score']
            risk_level = row['risk_level']
            pattern_count = row['pattern_count']
            
            logger.info(f"#{row['risk_rank']:2d}: Provider {provider_id} - {risk_score:.1f} ({risk_level}) - {pattern_count} patterns")
        
        # 11. Investigation recommendations
        high_risk_count = risk_summary['high_risk_providers']
        medium_risk_count = risk_summary['risk_level_distribution'].get('Medium', 0)
        total_flagged = high_risk_count + medium_risk_count
        
        logger.info(f"\n🚨 INVESTIGATION RECOMMENDATIONS:")
        logger.info(f"   IMMEDIATE PRIORITY: {high_risk_count} high-risk providers")
        logger.info(f"   SECONDARY REVIEW: {medium_risk_count} medium-risk providers")
        logger.info(f"   TOTAL FOR INVESTIGATION: {total_flagged} providers ({total_flagged/risk_summary['total_providers']*100:.1f}% of population)")
        
        # 12. Save high-sensitivity model
        model_path = f"models/high_sensitivity_isolation_forest_{timestamp}.joblib"
        os.makedirs("models", exist_ok=True)
        ml_model.save_model(model_path)
        logger.info(f"High-sensitivity model saved to: {model_path}")
        
        logger.info("\nHigh-sensitivity pipeline completed successfully!")
        logger.info("This configuration minimizes false negatives for maximum detection coverage.")
        
    except Exception as e:
        logger.error(f"High-sensitivity pipeline failed: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()