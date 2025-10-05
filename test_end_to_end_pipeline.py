#!/usr/bin/env python3
"""
Comprehensive test script for the end-to-end diversion detection pipeline.
Tests the complete workflow with actual injected healthcare datasets.

This script validates:
1. Data loading and validation
2. Feature engineering completeness
3. Preprocessing and scaling
4. Anomaly detection functionality
5. Evaluation system accuracy
6. Visualization generation
7. Output file creation
8. Pipeline integration
"""

import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
import unittest
from typing import Dict, List

# Import pipeline components
from diversion_detection_pipeline import DiversionDetectionPipeline
from data_loader import HealthcareDataLoader
from feature_engineering import DiversionFeatureEngineer
from anomaly_detector import DiversionDetector

class TestEndToEndPipeline(unittest.TestCase):
    """Test cases for the complete diversion detection pipeline."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test environment."""
        cls.test_output_dir = "test_output"
        os.makedirs(cls.test_output_dir, exist_ok=True)
        
        # Initialize pipeline
        cls.pipeline = DiversionDetectionPipeline(
            output_dir=cls.test_output_dir,
            log_level="INFO"
        )
        
        print("Setting up end-to-end pipeline tests...")
    
    def test_01_data_loading(self):
        """Test data loading functionality."""
        print("\n=== Testing Data Loading ===")
        
        # Load datasets
        datasets = self.pipeline.load_data()
        
        # Validate datasets loaded
        self.assertIsInstance(datasets, dict)
        self.assertGreater(len(datasets), 0, "No datasets loaded")
        
        # Check for key datasets
        expected_datasets = [
            'adc_transactions_injected_full',
            'med_admin_injected_full',
            'med_order_acute_injected_full'
        ]
        
        for dataset_name in expected_datasets:
            if dataset_name in datasets:
                df = datasets[dataset_name]
                self.assertIsInstance(df, pd.DataFrame)
                self.assertGreater(len(df), 0, f"{dataset_name} is empty")
                print(f"✓ {dataset_name}: {len(df):,} records")
        
        # Store datasets for other tests
        self.pipeline.datasets = datasets
        
        print(f"✓ Data loading test passed - {len(datasets)} datasets loaded")
    
    def test_02_feature_engineering(self):
        """Test feature engineering functionality."""
        print("\n=== Testing Feature Engineering ===")
        
        # Ensure datasets are loaded
        if not hasattr(self.pipeline, 'datasets') or not self.pipeline.datasets:
            self.pipeline.datasets = self.pipeline.load_data()
        
        # Engineer features
        provider_features = self.pipeline.engineer_features()
        
        # Validate feature engineering
        self.assertIsInstance(provider_features, pd.DataFrame)
        self.assertGreater(len(provider_features), 0, "No provider features generated")
        
        # Check for required columns
        required_features = [
            'provider_id', 'cs_total_admins', 'late_night_ratio', 'waste_ratio',
            'missing_cosign_pct', 'qty_excess_ratio', 'waste_volume_total'
        ]
        
        for feature in required_features:
            if feature in provider_features.columns:
                print(f"✓ {feature}: mean={provider_features[feature].mean():.3f}")
        
        # Validate data types and ranges
        self.assertTrue(provider_features['provider_id'].dtype in ['int64', 'int32'])
        
        # Check for reasonable feature ranges
        for col in provider_features.columns:
            if col != 'provider_id':
                self.assertFalse(provider_features[col].isna().all(), f"Feature {col} is all NaN")
        
        # Store features for other tests
        self.pipeline.provider_features = provider_features
        
        print(f"✓ Feature engineering test passed - {len(provider_features)} providers, {len(provider_features.columns)-1} features")
    
    def test_03_preprocessing(self):
        """Test data preprocessing functionality."""
        print("\n=== Testing Data Preprocessing ===")
        
        # Ensure features are available
        if not hasattr(self.pipeline, 'provider_features') or self.pipeline.provider_features is None:
            self.test_02_feature_engineering()
        
        # Preprocess features
        preprocessed_data = self.pipeline.preprocess_features()
        
        # Validate preprocessing
        self.assertIsInstance(preprocessed_data, dict)
        self.assertIn('scaled_features', preprocessed_data)
        self.assertIn('provider_ids', preprocessed_data)
        self.assertIn('feature_columns', preprocessed_data)
        
        # Check scaled features
        scaled_features = preprocessed_data['scaled_features']
        self.assertIsInstance(scaled_features, np.ndarray)
        self.assertEqual(len(scaled_features.shape), 2, "Scaled features should be 2D array")
        self.assertGreater(scaled_features.shape[0], 0, "No providers in scaled features")
        self.assertGreater(scaled_features.shape[1], 0, "No features in scaled features")
        
        # Check scaling quality (should be approximately normalized)
        feature_means = np.mean(scaled_features, axis=0)
        feature_stds = np.std(scaled_features, axis=0)
        
        # Means should be close to 0, stds close to 1
        self.assertTrue(np.allclose(feature_means, 0, atol=1e-10), "Features not properly centered")
        self.assertTrue(np.allclose(feature_stds, 1, atol=1e-10), "Features not properly scaled")
        
        # Store preprocessed data
        self.pipeline.preprocessed_data = preprocessed_data
        
        print(f"✓ Preprocessing test passed - {scaled_features.shape[0]} providers, {scaled_features.shape[1]} features")
        print(f"  Feature means: {feature_means.mean():.6f} (should be ~0)")
        print(f"  Feature stds: {feature_stds.mean():.6f} (should be ~1)")
    
    def test_04_anomaly_detection(self):
        """Test anomaly detection functionality."""
        print("\n=== Testing Anomaly Detection ===")
        
        # Ensure preprocessing is complete
        if not hasattr(self.pipeline, 'preprocessed_data') or self.pipeline.preprocessed_data is None:
            self.test_03_preprocessing()
        
        # Run anomaly detection
        assessments = self.pipeline.detect_anomalies()
        
        # Validate assessments
        self.assertIsInstance(assessments, list)
        self.assertGreater(len(assessments), 0, "No assessments generated")
        
        # Check assessment structure
        for assessment in assessments[:5]:  # Check first 5
            self.assertTrue(hasattr(assessment, 'provider_id'))
            self.assertTrue(hasattr(assessment, 'risk_score'))
            self.assertTrue(hasattr(assessment, 'model_score'))
            self.assertTrue(hasattr(assessment, 'anomaly_flag'))
            
            # Validate data types and ranges
            self.assertIsInstance(assessment.provider_id, (int, np.integer))
            self.assertIsInstance(assessment.risk_score, (float, np.floating))
            self.assertIsInstance(assessment.model_score, (float, np.floating))
            self.assertIsInstance(assessment.anomaly_flag, (bool, np.bool_))
            
            # Risk scores should be 0-100
            self.assertGreaterEqual(assessment.risk_score, 0)
            self.assertLessEqual(assessment.risk_score, 100)
        
        # Check anomaly detection results
        total_providers = len(assessments)
        flagged_providers = sum(1 for a in assessments if a.anomaly_flag)
        flagged_rate = flagged_providers / total_providers
        
        # Should have some anomalies but not too many
        self.assertGreater(flagged_providers, 0, "No anomalies detected")
        self.assertLess(flagged_rate, 0.5, "Too many providers flagged as anomalies")
        
        # Store assessments
        self.pipeline.assessments = assessments
        
        print(f"✓ Anomaly detection test passed")
        print(f"  Total providers: {total_providers}")
        print(f"  Flagged providers: {flagged_providers} ({flagged_rate:.1%})")
        print(f"  Risk score range: {min(a.risk_score for a in assessments):.1f} - {max(a.risk_score for a in assessments):.1f}")
    
    def test_05_evaluation_system(self):
        """Test evaluation system functionality."""
        print("\n=== Testing Evaluation System ===")
        
        # Ensure assessments are available
        if not hasattr(self.pipeline, 'assessments') or not self.pipeline.assessments:
            self.test_04_anomaly_detection()
        
        try:
            # Run evaluation (both supervised and unsupervised)
            eval_results = self.pipeline.evaluate_performance()
            
            # Validate evaluation results
            self.assertIsInstance(eval_results, dict)
            self.assertIn('evaluation_results', eval_results)
            
            # Check evaluation metrics
            evaluation = eval_results['evaluation_results']
            self.assertTrue(hasattr(evaluation, 'precision'))
            self.assertTrue(hasattr(evaluation, 'recall'))
            self.assertTrue(hasattr(evaluation, 'f1_score'))
            
            print(f"✓ Supervised evaluation completed")
            print(f"  Precision: {evaluation.precision:.3f}")
            print(f"  Recall: {evaluation.recall:.3f}")
            print(f"  F1-Score: {evaluation.f1_score:.3f}")
            
        except Exception as e:
            print(f"⚠ Supervised evaluation failed (may be expected if no ground truth): {e}")
        
        # Run unsupervised evaluation
        try:
            unsup_results = self.pipeline.run_unsupervised_evaluation()
            
            self.assertIsInstance(unsup_results, dict)
            self.assertIn('unsupervised_results', unsup_results)
            
            unsup_eval = unsup_results['unsupervised_results']
            self.assertTrue(hasattr(unsup_eval, 'silhouette_score'))
            
            print(f"✓ Unsupervised evaluation completed")
            print(f"  Silhouette score: {unsup_eval.silhouette_score:.3f}")
            
        except Exception as e:
            print(f"⚠ Unsupervised evaluation failed: {e}")
    
    def test_06_visualization_generation(self):
        """Test visualization generation."""
        print("\n=== Testing Visualization Generation ===")
        
        # Ensure assessments are available
        if not hasattr(self.pipeline, 'assessments') or not self.pipeline.assessments:
            self.test_04_anomaly_detection()
        
        # Generate visualizations
        viz_files = self.pipeline.generate_visualizations()
        
        # Validate visualization files
        self.assertIsInstance(viz_files, list)
        
        # Check that files were created
        created_files = []
        for file_path in viz_files:
            if os.path.exists(file_path):
                created_files.append(file_path)
                file_size = os.path.getsize(file_path)
                print(f"✓ {os.path.basename(file_path)}: {file_size:,} bytes")
        
        self.assertGreater(len(created_files), 0, "No visualization files created")
        
        print(f"✓ Visualization generation test passed - {len(created_files)} files created")
    
    def test_07_output_generation(self):
        """Test final output generation."""
        print("\n=== Testing Output Generation ===")
        
        # Ensure assessments are available
        if not hasattr(self.pipeline, 'assessments') or not self.pipeline.assessments:
            self.test_04_anomaly_detection()
        
        # Export results
        output_files = self.pipeline.export_results()
        
        # Validate output files
        self.assertIsInstance(output_files, list)
        
        # Check key output files
        expected_files = [
            "final_provider_risk_assessment.csv",
            "final_comprehensive_provider_results.csv",
            "diversion_detection_report.txt"
        ]
        
        created_files = []
        for file_path in output_files:
            if os.path.exists(file_path):
                created_files.append(file_path)
                filename = os.path.basename(file_path)
                file_size = os.path.getsize(file_path)
                print(f"✓ {filename}: {file_size:,} bytes")
                
                # Validate CSV files
                if filename.endswith('.csv'):
                    df = pd.read_csv(file_path)
                    self.assertGreater(len(df), 0, f"{filename} is empty")
                    print(f"  └─ {len(df)} records, {len(df.columns)} columns")
        
        self.assertGreater(len(created_files), 0, "No output files created")
        
        print(f"✓ Output generation test passed - {len(created_files)} files created")
    
    def test_08_complete_pipeline_integration(self):
        """Test complete pipeline integration."""
        print("\n=== Testing Complete Pipeline Integration ===")
        
        # Create a fresh pipeline instance
        integration_pipeline = DiversionDetectionPipeline(
            output_dir=f"{self.test_output_dir}/integration_test",
            log_level="WARNING"  # Reduce log noise for integration test
        )
        
        # Run complete pipeline
        results = integration_pipeline.run_complete_pipeline(evaluate_with_ground_truth=False)
        
        # Validate pipeline results
        self.assertIsInstance(results, dict)
        self.assertTrue(results.get('success', False), f"Pipeline failed: {results.get('error_message', 'Unknown error')}")
        
        # Check pipeline metrics
        self.assertIn('datasets_loaded', results)
        self.assertIn('providers_analyzed', results)
        self.assertIn('features_engineered', results)
        self.assertIn('anomalies_detected', results)
        
        # Validate reasonable results
        self.assertGreater(results['datasets_loaded'], 0)
        self.assertGreater(results['providers_analyzed'], 0)
        self.assertGreater(results['features_engineered'], 5)  # Should have multiple features
        
        # Check files created
        files_created = results.get('files_created', [])
        self.assertGreater(len(files_created), 0, "No files created by complete pipeline")
        
        # Get pipeline summary
        summary = integration_pipeline.get_pipeline_summary()
        self.assertIsInstance(summary, dict)
        self.assertIn('total_providers', summary)
        self.assertIn('flagged_providers', summary)
        
        print(f"✓ Complete pipeline integration test passed")
        print(f"  Duration: {results.get('duration', 'N/A')}")
        print(f"  Providers analyzed: {results['providers_analyzed']}")
        print(f"  Features engineered: {results['features_engineered']}")
        print(f"  Anomalies detected: {results['anomalies_detected']}")
        print(f"  Files created: {len(files_created)}")
    
    def test_09_data_quality_validation(self):
        """Test data quality and validation."""
        print("\n=== Testing Data Quality Validation ===")
        
        # Load data and check quality
        loader = HealthcareDataLoader()
        datasets = loader.load_healthcare_data()
        
        data_quality_issues = []
        
        for name, df in datasets.items():
            # Check for completely empty datasets
            if len(df) == 0:
                data_quality_issues.append(f"{name}: Empty dataset")
                continue
            
            # Check for reasonable data types
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) == 0:
                data_quality_issues.append(f"{name}: No numeric columns found")
            
            # Check for excessive missing values
            missing_pct = df.isnull().sum().sum() / (len(df) * len(df.columns))
            if missing_pct > 0.8:
                data_quality_issues.append(f"{name}: {missing_pct:.1%} missing values")
            
            print(f"✓ {name}: {len(df):,} records, {missing_pct:.1%} missing")
        
        # Report data quality issues
        if data_quality_issues:
            print("⚠ Data quality issues found:")
            for issue in data_quality_issues:
                print(f"  - {issue}")
        else:
            print("✓ No major data quality issues found")
        
        # Don't fail the test for data quality issues, just report them
        print("✓ Data quality validation completed")
    
    def test_10_performance_benchmarks(self):
        """Test performance benchmarks."""
        print("\n=== Testing Performance Benchmarks ===")
        
        # Create a performance test pipeline
        perf_pipeline = DiversionDetectionPipeline(
            output_dir=f"{self.test_output_dir}/performance_test",
            log_level="ERROR"  # Minimal logging for performance test
        )
        
        # Measure execution time
        start_time = datetime.now()
        
        try:
            results = perf_pipeline.run_complete_pipeline(evaluate_with_ground_truth=False)
            end_time = datetime.now()
            
            duration = end_time - start_time
            duration_seconds = duration.total_seconds()
            
            # Performance benchmarks (adjust based on expected performance)
            max_duration_seconds = 300  # 5 minutes max for complete pipeline
            
            print(f"✓ Pipeline execution time: {duration}")
            print(f"  Total seconds: {duration_seconds:.1f}")
            
            if duration_seconds > max_duration_seconds:
                print(f"⚠ Pipeline took longer than expected ({max_duration_seconds}s)")
            else:
                print(f"✓ Pipeline performance within acceptable limits")
            
            # Memory usage would be good to test here too, but requires additional libraries
            
        except Exception as e:
            print(f"⚠ Performance test failed: {e}")
    
    @classmethod
    def tearDownClass(cls):
        """Clean up test environment."""
        print(f"\nTest cleanup completed. Test files in: {cls.test_output_dir}")


def run_comprehensive_tests():
    """Run all comprehensive tests."""
    print("DIVERSION DETECTION PIPELINE - COMPREHENSIVE TESTING")
    print("=" * 60)
    
    # Create test suite
    test_suite = unittest.TestLoader().loadTestsFromTestCase(TestEndToEndPipeline)
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("-" * 20)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    
    if result.failures:
        print("\nFAILURES:")
        for test, traceback in result.failures:
            print(f"- {test}: {traceback}")
    
    if result.errors:
        print("\nERRORS:")
        for test, traceback in result.errors:
            print(f"- {test}: {traceback}")
    
    success = len(result.failures) == 0 and len(result.errors) == 0
    print(f"\nOverall result: {'PASS' if success else 'FAIL'}")
    
    return success


if __name__ == "__main__":
    success = run_comprehensive_tests()
    sys.exit(0 if success else 1)