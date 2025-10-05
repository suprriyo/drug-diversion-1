#!/usr/bin/env python3
"""
Complete Isolation Forest anomaly detection pipeline for provider diversion patterns.
Integrates data loading, feature engineering, preprocessing, and anomaly detection.

This script implements Task 4: Develop Isolation Forest anomaly detection
Requirements: 3.1, 3.2, 3.3, 3.4
"""

import pandas as pd
import numpy as np
import logging
import sys
from pathlib import Path

# Import our custom modules
from data_loader import HealthcareDataLoader, ProviderAggregator
from feature_engineering import DiversionFeatureEngineer
from data_preprocessor import DataPreprocessor
from anomaly_detector import DiversionDetector

def setup_logging():
    """Configure logging for the pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('anomaly_detection.log')
        ]
    )

def load_and_prepare_data():
    """Load healthcare data and compute provider-level features."""
    logger = logging.getLogger(__name__)
    logger.info("=== STEP 1: Loading and preparing data ===")
    
    # Load healthcare datasets
    loader = HealthcareDataLoader()
    datasets = loader.load_healthcare_data()
    
    if not datasets:
        raise ValueError("No datasets loaded successfully")
    
    logger.info(f"Loaded {len(datasets)} datasets:")
    for name, df in datasets.items():
        logger.info(f"  - {name}: {len(df)} records, {len(df.columns)} columns")
    
    # Compute provider-level features using feature engineering
    feature_engineer = DiversionFeatureEngineer()
    provider_features = feature_engineer.compute_provider_features(datasets)
    
    if provider_features.empty:
        raise ValueError("No provider features computed")
    
    logger.info(f"Computed features for {len(provider_features)} providers")
    logger.info(f"Feature columns: {list(provider_features.columns)}")
    
    return provider_features

def preprocess_features(provider_features):
    """Preprocess and scale provider features for Isolation Forest."""
    logger = logging.getLogger(__name__)
    logger.info("=== STEP 2: Preprocessing features ===")
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Run complete preprocessing pipeline
    preprocessing_results = preprocessor.preprocess_for_isolation_forest(provider_features)
    
    logger.info(f"Preprocessing completed:")
    logger.info(f"  - Providers: {preprocessing_results['n_providers']}")
    logger.info(f"  - Features: {preprocessing_results['n_features']}")
    logger.info(f"  - Scaled features shape: {preprocessing_results['scaled_features'].shape}")
    
    return preprocessing_results

def run_anomaly_detection(preprocessing_results, contamination=0.1):
    """Run Isolation Forest anomaly detection."""
    logger = logging.getLogger(__name__)
    logger.info("=== STEP 3: Running Isolation Forest anomaly detection ===")
    
    # Extract preprocessed data
    scaled_features = preprocessing_results['scaled_features']
    provider_ids = preprocessing_results['provider_ids']
    feature_names = preprocessing_results['feature_columns']
    
    # Initialize detector with specified contamination rate
    detector = DiversionDetector(
        contamination=contamination,
        n_estimators=100,
        random_state=42
    )
    
    # Run complete anomaly detection pipeline
    assessments = detector.detect_provider_anomalies(
        scaled_features, provider_ids, feature_names
    )
    
    logger.info(f"Anomaly detection completed for {len(assessments)} providers")
    
    return detector, assessments

def analyze_results(assessments, detector, preprocessing_results):
    """Analyze and report anomaly detection results."""
    logger = logging.getLogger(__name__)
    logger.info("=== STEP 4: Analyzing results ===")
    
    # Basic statistics
    risk_scores = [a.risk_score for a in assessments]
    anomaly_flags = [a.anomaly_flag for a in assessments]
    
    logger.info(f"Risk score statistics:")
    logger.info(f"  - Mean: {np.mean(risk_scores):.1f}")
    logger.info(f"  - Median: {np.median(risk_scores):.1f}")
    logger.info(f"  - Std: {np.std(risk_scores):.1f}")
    logger.info(f"  - Range: [{min(risk_scores):.1f}, {max(risk_scores):.1f}]")
    
    # Anomaly counts
    n_anomalies = sum(anomaly_flags)
    anomaly_rate = n_anomalies / len(assessments)
    logger.info(f"Anomaly detection:")
    logger.info(f"  - Total anomalies: {n_anomalies}")
    logger.info(f"  - Anomaly rate: {anomaly_rate:.1%}")
    
    # Risk distribution
    high_risk = len([a for a in assessments if a.risk_score >= 80])
    medium_risk = len([a for a in assessments if 50 <= a.risk_score < 80])
    low_risk = len([a for a in assessments if a.risk_score < 50])
    
    logger.info(f"Risk distribution:")
    logger.info(f"  - High risk (>=80): {high_risk} ({high_risk/len(assessments):.1%})")
    logger.info(f"  - Medium risk (50-79): {medium_risk} ({medium_risk/len(assessments):.1%})")
    logger.info(f"  - Low risk (<50): {low_risk} ({low_risk/len(assessments):.1%})")
    
    # Top risky providers
    logger.info(f"Top 10 highest risk providers:")
    for i, assessment in enumerate(assessments[:10]):
        logger.info(f"  {i+1:2d}. Provider {assessment.provider_id}: "
                   f"Risk={assessment.risk_score:.1f}, "
                   f"Score={assessment.model_score:.3f}, "
                   f"Anomaly={assessment.anomaly_flag}")
    
    # Feature importance
    try:
        importance = detector.get_feature_importance(preprocessing_results['scaled_features'])
        logger.info(f"Top 5 most important features:")
        for i, (feature, imp) in enumerate(list(importance.items())[:5]):
            logger.info(f"  {i+1}. {feature}: {imp:.3f}")
    except Exception as e:
        logger.warning(f"Could not calculate feature importance: {e}")
    
    return {
        'risk_statistics': {
            'mean': np.mean(risk_scores),
            'median': np.median(risk_scores),
            'std': np.std(risk_scores),
            'min': min(risk_scores),
            'max': max(risk_scores)
        },
        'anomaly_statistics': {
            'total_anomalies': n_anomalies,
            'anomaly_rate': anomaly_rate,
            'high_risk_count': high_risk,
            'medium_risk_count': medium_risk,
            'low_risk_count': low_risk
        }
    }

def export_results(assessments, detector, analysis_results):
    """Export results to files."""
    logger = logging.getLogger(__name__)
    logger.info("=== STEP 5: Exporting results ===")
    
    # Export provider risk assessments to CSV
    output_csv = 'provider_diversion_risk_scores.csv'
    detector.export_results_to_csv(assessments, output_csv)
    logger.info(f"Exported provider risk scores to {output_csv}")
    
    # Save the trained model
    model_file = 'diversion_isolation_forest_model.pkl'
    detector.save_model(model_file)
    logger.info(f"Saved trained model to {model_file}")
    
    # Create summary report
    summary_file = 'anomaly_detection_summary.txt'
    with open(summary_file, 'w') as f:
        f.write("Provider Diversion Anomaly Detection Summary\n")
        f.write("=" * 50 + "\n\n")
        
        f.write(f"Total Providers Analyzed: {len(assessments)}\n")
        f.write(f"Contamination Rate: {detector.contamination:.1%}\n")
        f.write(f"Model Parameters: n_estimators={detector.n_estimators}, "
                f"random_state={detector.random_state}\n\n")
        
        f.write("Risk Score Statistics:\n")
        stats = analysis_results['risk_statistics']
        f.write(f"  Mean: {stats['mean']:.1f}\n")
        f.write(f"  Median: {stats['median']:.1f}\n")
        f.write(f"  Standard Deviation: {stats['std']:.1f}\n")
        f.write(f"  Range: [{stats['min']:.1f}, {stats['max']:.1f}]\n\n")
        
        f.write("Anomaly Detection Results:\n")
        anom_stats = analysis_results['anomaly_statistics']
        f.write(f"  Total Anomalies: {anom_stats['total_anomalies']}\n")
        f.write(f"  Anomaly Rate: {anom_stats['anomaly_rate']:.1%}\n\n")
        
        f.write("Risk Distribution:\n")
        f.write(f"  High Risk (>=80): {anom_stats['high_risk_count']}\n")
        f.write(f"  Medium Risk (50-79): {anom_stats['medium_risk_count']}\n")
        f.write(f"  Low Risk (<50): {anom_stats['low_risk_count']}\n\n")
        
        f.write("Top 10 Highest Risk Providers:\n")
        for i, assessment in enumerate(assessments[:10]):
            f.write(f"  {i+1:2d}. Provider {assessment.provider_id}: "
                   f"Risk={assessment.risk_score:.1f}, "
                   f"Anomaly={assessment.anomaly_flag}\n")
    
    logger.info(f"Created summary report: {summary_file}")
    
    return {
        'csv_file': output_csv,
        'model_file': model_file,
        'summary_file': summary_file
    }

def validate_injected_patterns(assessments):
    """Validate detection against known injected patterns if available."""
    logger = logging.getLogger(__name__)
    logger.info("=== STEP 6: Validating against injected patterns ===")
    
    # This would be implemented if we have ground truth about injected patterns
    # For now, we'll just log that this step would validate performance
    logger.info("Validation against injected patterns would be performed here")
    logger.info("This requires ground truth labels about which providers have injected patterns")
    
    # Check if we can identify any patterns in the results
    high_risk_providers = [a for a in assessments if a.risk_score >= 80]
    if high_risk_providers:
        logger.info(f"Identified {len(high_risk_providers)} high-risk providers for manual review")
        logger.info("These providers should be investigated for potential diversion patterns")

def main():
    """Main pipeline execution."""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Starting Provider Diversion Anomaly Detection Pipeline")
        logger.info("=" * 60)
        
        # Step 1: Load and prepare data
        provider_features = load_and_prepare_data()
        
        # Step 2: Preprocess features
        preprocessing_results = preprocess_features(provider_features)
        
        # Step 3: Run anomaly detection
        detector, assessments = run_anomaly_detection(preprocessing_results)
        
        # Step 4: Analyze results
        analysis_results = analyze_results(assessments, detector, preprocessing_results)
        
        # Step 5: Export results
        output_files = export_results(assessments, detector, analysis_results)
        
        # Step 6: Validate against injected patterns
        validate_injected_patterns(assessments)
        
        logger.info("=" * 60)
        logger.info("Pipeline completed successfully!")
        logger.info(f"Output files created:")
        for file_type, filename in output_files.items():
            logger.info(f"  - {file_type}: {filename}")
        
        return assessments, detector, analysis_results
        
    except Exception as e:
        logger.error(f"Pipeline failed with error: {e}")
        raise

if __name__ == "__main__":
    # Run the complete pipeline
    assessments, detector, results = main()