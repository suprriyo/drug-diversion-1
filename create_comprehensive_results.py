#!/usr/bin/env python3
"""
Create comprehensive provider results combining risk assessments with engineered features.

This script creates a single CSV file containing:
- Provider ID
- Risk score
- Model score  
- Anomaly flag
- All engineered diversion pattern features

Usage: python create_comprehensive_results.py
"""

import pandas as pd
import logging
import sys
from pathlib import Path
from typing import List
from anomaly_detector import ProviderRiskAssessment
from evaluation_system import DiversionEvaluationSystem

def setup_logging():
    """Set up logging configuration."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger(__name__)

def load_risk_assessments(filepath: str = "provider_diversion_risk_scores.csv") -> List[ProviderRiskAssessment]:
    """Load existing risk assessment results from CSV file."""
    logger = logging.getLogger(__name__)
    logger.info(f"Loading risk assessments from {filepath}")
    
    df = pd.read_csv(filepath)
    
    assessments = []
    for _, row in df.iterrows():
        # Determine anomaly flag
        if 'anomaly_flag' in df.columns:
            anomaly_flag = bool(row['anomaly_flag'])
        else:
            # Use risk score threshold
            anomaly_flag = row['risk_score'] > 50.0
        
        assessment = ProviderRiskAssessment(
            provider_id=int(row['provider_id']),
            risk_score=float(row['risk_score']),
            model_score=float(row['model_score']),
            anomaly_flag=anomaly_flag
        )
        assessments.append(assessment)
    
    logger.info(f"Loaded {len(assessments)} risk assessments")
    return assessments

def create_comprehensive_results():
    """Create comprehensive results file combining risk assessments with features."""
    logger = setup_logging()
    
    logger.info("=" * 60)
    logger.info("CREATING COMPREHENSIVE PROVIDER RESULTS")
    logger.info("=" * 60)
    
    # Check required files
    required_files = ["provider_diversion_risk_scores.csv", "provider_diversion_features.csv"]
    missing_files = [f for f in required_files if not Path(f).exists()]
    
    if missing_files:
        logger.error(f"Missing required files: {missing_files}")
        logger.error("Please ensure you have:")
        logger.error("  - provider_diversion_risk_scores.csv (from anomaly detection)")
        logger.error("  - provider_diversion_features.csv (from feature engineering)")
        return False
    
    try:
        # Load risk assessments
        logger.info("Loading risk assessment results...")
        assessments = load_risk_assessments("provider_diversion_risk_scores.csv")
        
        # Initialize evaluation system
        logger.info("Initializing evaluation system...")
        evaluator = DiversionEvaluationSystem()
        
        # Create comprehensive results
        logger.info("Creating comprehensive results file...")
        output_file = evaluator.export_comprehensive_results(
            assessments=assessments,
            features_file="provider_diversion_features.csv",
            output_file="comprehensive_provider_results.csv"
        )
        
        logger.info("=" * 60)
        logger.info("COMPREHENSIVE RESULTS CREATED SUCCESSFULLY!")
        logger.info("=" * 60)
        logger.info(f"Output file: {output_file}")
        
        # Show sample of results
        logger.info("\nSample of comprehensive results:")
        df = pd.read_csv(output_file)
        logger.info(f"Total providers: {len(df)}")
        logger.info(f"Columns: {list(df.columns)}")
        
        # Show top 5 highest risk providers
        logger.info("\nTop 5 highest risk providers:")
        top_5 = df.head(5)
        for _, row in top_5.iterrows():
            logger.info(f"  Provider {row['provider_id']}: Risk={row['risk_score']:.1f}, "
                       f"Anomaly={row['anomaly_flag']}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error creating comprehensive results: {e}")
        return False

if __name__ == "__main__":
    success = create_comprehensive_results()
    if not success:
        sys.exit(1)
    
    print("\n" + "="*60)
    print("SUCCESS! Comprehensive provider results created.")
    print("="*60)
    print("File: comprehensive_provider_results.csv")
    print("\nThis file contains:")
    print("  ✓ Provider ID")
    print("  ✓ Risk score")
    print("  ✓ Model score")
    print("  ✓ Anomaly flag")
    print("  ✓ Risk rank")
    print("  ✓ All 12 engineered diversion pattern features")
    print("\nThe file is sorted by risk score (highest risk first).")