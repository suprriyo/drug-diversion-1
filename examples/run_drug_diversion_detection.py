"""
Complete drug diversion detection pipeline using actual healthcare data.

This script runs the full pipeline:
1. Load healthcare data
2. Run pattern detection
3. Create feature matrix
4. Train ML model
5. Generate risk scores
6. Export results
"""

import pandas as pd
import numpy as np
import logging
import sys
import os
from datetime import datetime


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
    """Run the complete drug diversion detection pipeline."""
    
    logger.info("Starting Drug Diversion Detection Pipeline")
    logger.info("=" * 50)
    
    try:
        # 1. Load configuration
        logger.info("Loading configuration...")
        config = get_config()
        
        # 2. Load healthcare data
        logger.info("Loading healthcare data...")
        data_loader = DataLoader("output")  # Use the output directory
        data = data_loader.load_data()
        
        if not data:
            logger.error("No data loaded. Please check data files.")
            return
        
        # Validate data
        data_loader.validate_data()
        
        logger.info(f"Loaded {len(data)} data tables:")
        for table_name, df in data.items():
            logger.info(f"  - {table_name}: {len(df)} records")
        
        # 3. Get controlled substances list
        controlled_substances = data_loader.get_controlled_substances()
        logger.info(f"Identified {len(controlled_substances)} controlled substances")
        
        # 4. Feature engineering - run pattern detection and create feature matrix
        logger.info("Running pattern detection and feature engineering...")
        feature_engineer = FeatureEngineer(config)
        
        # Create feature matrix (this runs all pattern detectors)
        feature_matrix = feature_engineer.create_feature_matrix(data, controlled_substances)
        
        if feature_matrix.empty:
            logger.error("Feature matrix is empty. Cannot proceed with ML training.")
            return
        
        logger.info(f"Created feature matrix: {len(feature_matrix)} providers, {len(feature_matrix.columns)-1} features")
        
        # Display feature summary
        feature_summary = feature_engineer.get_feature_summary(feature_matrix)
        logger.info(f"Feature summary: {feature_summary['total_providers']} providers analyzed")
        
        # 5. Normalize features for ML
        logger.info("Normalizing features...")
        normalized_features = feature_engineer.normalize_features(feature_matrix, fit_scaler=True)
        
        # 6. Train ML model
        logger.info("Training Isolation Forest model...")
        ml_model = IsolationForestModel(config)
        
        training_results = ml_model.train(normalized_features)
        logger.info("Model training completed:")
        logger.info(f"  - Samples: {training_results['n_samples']}")
        logger.info(f"  - Features: {training_results['n_features']}")
        
        # 7. Generate ML predictions
        logger.info("Generating ML predictions...")
        ml_predictions = ml_model.predict(normalized_features)
        
        anomaly_count = ml_predictions['is_anomaly'].sum()
        anomaly_rate = anomaly_count / len(ml_predictions) * 100
        logger.info(f"ML predictions: {anomaly_count} anomalies detected ({anomaly_rate:.1f}%)")
        
        # 8. Get feature importance
        feature_importance = ml_model.get_feature_importance()
        
        # 9. Calculate risk scores
        logger.info("Calculating comprehensive risk scores...")
        risk_scorer = RiskScorer(config)
        
        risk_results = risk_scorer.calculate_risk_scores(
            ml_predictions,
            feature_matrix,
            feature_importance
        )
        
        # Display risk summary
        risk_summary = risk_scorer.get_risk_summary()
        logger.info("Risk scoring completed:")
        logger.info(f"  - Total providers: {risk_summary['total_providers']}")
        logger.info(f"  - High risk: {risk_summary['high_risk_providers']}")
        logger.info(f"  - Risk levels: {risk_summary['risk_level_distribution']}")
        
        # 10. Export results
        logger.info("Exporting results...")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exported_files = risk_scorer.export_results(f"drug_diversion_{timestamp}")
        
        logger.info("Results exported:")
        for file_type, filepath in exported_files.items():
            logger.info(f"  - {file_type}: {filepath}")
        
        # 11. Display top 10 highest risk providers
        logger.info("\nTOP 10 HIGHEST RISK PROVIDERS:")
        logger.info("-" * 40)
        
        top_providers = risk_scorer.get_provider_rankings(top_n=10)
        
        for idx, row in top_providers.iterrows():
            provider_id = row['provider_id']
            risk_score = row['combined_risk_score']
            risk_level = row['risk_level']
            pattern_count = row['pattern_count']
            
            logger.info(f"#{row['risk_rank']:2d}: Provider {provider_id} - {risk_score:.1f} ({risk_level}) - {pattern_count} patterns")
        
        # 12. Save model for future use
        model_path = f"models/isolation_forest_{timestamp}.joblib"
        os.makedirs("models", exist_ok=True)
        ml_model.save_model(model_path)
        logger.info(f"Model saved to: {model_path}")
        
        logger.info("\nPipeline completed successfully!")
        logger.info(f"Check the output directory for detailed results: {config.get('output_dir', 'output')}")
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()