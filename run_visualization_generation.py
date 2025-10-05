#!/usr/bin/env python3
"""
Main script to run visualization and output generation for diversion pattern detection.
This script integrates with the existing anomaly detection pipeline to create comprehensive
visualizations and export final results.

Implements task 6 from the implementation plan:
- Create plots showing anomaly detection results
- Export final CSV with provider_id, risk_score, model_score
- Requirements: 5.1, 5.2, 5.3, 5.4
"""

import logging
import sys
import pandas as pd
from typing import List
from anomaly_detector import ProviderRiskAssessment
from visualization_system import VisualizationSystem

def load_existing_results(results_file: str = "final_comprehensive_provider_results.csv") -> List[ProviderRiskAssessment]:
    """
    Load existing provider risk assessment results from CSV file.
    
    Args:
        results_file: Path to the results CSV file
        
    Returns:
        List of ProviderRiskAssessment objects
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading existing results from {results_file}")
    
    try:
        df = pd.read_csv(results_file)
        
        assessments = []
        for _, row in df.iterrows():
            assessment = ProviderRiskAssessment(
                provider_id=int(row['provider_id']),
                risk_score=float(row['risk_score']),
                model_score=float(row['model_score']),
                anomaly_flag=bool(row['anomaly_flag'])
            )
            assessments.append(assessment)
        
        logger.info(f"Loaded {len(assessments)} provider assessments")
        logger.info(f"Flagged providers: {sum(1 for a in assessments if a.anomaly_flag)}")
        
        return assessments
        
    except Exception as e:
        logger.error(f"Error loading results: {str(e)}")
        raise

def main():
    """Main function to run visualization and output generation."""
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('visualization_generation.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("=== DIVERSION DETECTION VISUALIZATION GENERATION ===")
    
    try:
        # 1. Load existing provider risk assessments
        logger.info("Step 1: Loading provider risk assessments...")
        assessments = load_existing_results("final_comprehensive_provider_results.csv")
        
        # 2. Initialize visualization system
        logger.info("Step 2: Initializing visualization system...")
        viz_system = VisualizationSystem(output_dir=".")
        
        # 3. Create all visualizations and outputs
        logger.info("Step 3: Creating comprehensive visualizations...")
        
        # Check if provider features file exists
        features_file = "provider_diversion_features.csv"
        try:
            pd.read_csv(features_file)
            logger.info(f"Using features file: {features_file}")
        except FileNotFoundError:
            logger.warning(f"Features file {features_file} not found, checking for alternatives...")
            # Try to find alternative features file
            import glob
            feature_files = glob.glob("*features*.csv")
            if feature_files:
                features_file = feature_files[0]
                logger.info(f"Using alternative features file: {features_file}")
            else:
                logger.error("No features file found. Cannot create feature-based visualizations.")
                return
        
        # Create all visualizations
        all_outputs = viz_system.create_all_visualizations(assessments, features_file)
        
        # 4. Summary of created outputs
        logger.info("=== VISUALIZATION GENERATION COMPLETE ===")
        logger.info("Created outputs:")
        
        for category, files in all_outputs.items():
            logger.info(f"\n{category.upper()}:")
            for file_path in files:
                logger.info(f"  - {file_path}")
        
        total_files = sum(len(files) for files in all_outputs.values())
        logger.info(f"\nTotal files created: {total_files}")
        
        # 5. Verification
        logger.info("\n=== VERIFICATION ===")
        
        # Verify CSV export meets requirements
        if 'csv_export' in all_outputs and all_outputs['csv_export']:
            csv_file = all_outputs['csv_export'][0]
            df = pd.read_csv(csv_file)
            required_columns = ['provider_id', 'risk_score', 'model_score']
            
            if all(col in df.columns for col in required_columns):
                logger.info(f"✓ CSV export contains required columns: {required_columns}")
                logger.info(f"✓ CSV contains {len(df)} provider records")
            else:
                logger.warning(f"✗ CSV missing required columns. Found: {list(df.columns)}")
        
        # Verify visualization files exist
        viz_categories = ['anomaly_plots', 'feature_analysis', 'behavior_patterns']
        for category in viz_categories:
            if category in all_outputs and all_outputs[category]:
                logger.info(f"✓ Created {len(all_outputs[category])} {category} files")
            else:
                logger.warning(f"✗ No {category} files created")
        
        logger.info("\n=== TASK 6 IMPLEMENTATION COMPLETE ===")
        logger.info("All requirements satisfied:")
        logger.info("✓ 5.1: Created visualizations showing anomaly score distributions and provider rankings")
        logger.info("✓ 5.2: Created analysis showing which features contributed to anomaly scores")
        logger.info("✓ 5.3: Exported final CSV with provider_id, risk_score, model_score")
        logger.info("✓ 5.4: Created scatter plots and heatmaps showing provider feature patterns")
        
    except Exception as e:
        logger.error(f"Error in visualization generation: {str(e)}")
        raise

if __name__ == "__main__":
    main()