"""
Model Result Versioning System

Tracks different versions of model results, configurations, and performance
to enable comparison and analysis of changes over time.
"""

import pandas as pd
import json
import os
from datetime import datetime
from typing import Dict, Any, List, Optional
import hashlib
import logging

logger = logging.getLogger(__name__)


class ModelVersionManager:
    """
    Manages different versions of model results and configurations.
    
    Tracks:
    - Model configurations
    - Performance metrics
    - Risk score distributions
    - Top providers identified
    - Feature importance
    """
    
    def __init__(self, base_dir: str = "versions"):
        """
        Initialize version manager.
        
        Args:
            base_dir: Base directory for storing versions
        """
        self.base_dir = base_dir
        self.versions_file = os.path.join(base_dir, "version_registry.json")
        
        # Create directories
        os.makedirs(base_dir, exist_ok=True)
        os.makedirs(os.path.join(base_dir, "results"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "configs"), exist_ok=True)
        os.makedirs(os.path.join(base_dir, "reports"), exist_ok=True)
        
        # Load existing versions
        self.versions = self._load_versions()
    
    def create_version(self, 
                      config: Dict[str, Any],
                      results_df: pd.DataFrame,
                      feature_importance: Dict[str, float] = None,
                      description: str = "",
                      tags: List[str] = None) -> str:
        """
        Create a new version with results and configuration.
        
        Args:
            config: Model configuration used
            results_df: DataFrame with provider risk scores
            feature_importance: Feature importance weights
            description: Human-readable description of this version
            tags: Tags for categorizing versions (e.g., ['high-sensitivity', 'production'])
            
        Returns:
            Version ID string
        """
        # Generate version ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config_hash = self._hash_config(config)
        version_id = f"v{timestamp}_{config_hash[:8]}"
        
        logger.info(f"Creating version: {version_id}")
        
        # Calculate performance metrics
        performance_metrics = self._calculate_performance_metrics(results_df)
        
        # Save results
        results_file = os.path.join(self.base_dir, "results", f"{version_id}_results.csv")
        results_df.to_csv(results_file, index=False)
        
        # Save configuration
        config_file = os.path.join(self.base_dir, "configs", f"{version_id}_config.json")
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2, default=str)
        
        # Save feature importance if provided
        importance_file = None
        if feature_importance:
            importance_file = os.path.join(self.base_dir, "configs", f"{version_id}_importance.json")
            with open(importance_file, 'w') as f:
                json.dump(feature_importance, f, indent=2)
        
        # Create version metadata
        version_metadata = {
            'version_id': version_id,
            'timestamp': datetime.now().isoformat(),
            'description': description,
            'tags': tags or [],
            'config_hash': config_hash,
            'files': {
                'results': results_file,
                'config': config_file,
                'importance': importance_file
            },
            'performance': performance_metrics,
            'provider_count': len(results_df)
        }
        
        # Add to version registry
        self.versions[version_id] = version_metadata
        self._save_versions()
        
        # Generate comparison report
        self._generate_version_report(version_id)
        
        logger.info(f"Version {version_id} created successfully")
        return version_id
    
    def compare_versions(self, version_ids: List[str]) -> pd.DataFrame:
        """
        Compare multiple versions side by side.
        
        Args:
            version_ids: List of version IDs to compare
            
        Returns:
            DataFrame with comparison metrics
        """
        if not version_ids:
            return pd.DataFrame()
        
        comparison_data = []
        
        for version_id in version_ids:
            if version_id not in self.versions:
                logger.warning(f"Version {version_id} not found")
                continue
            
            version_info = self.versions[version_id]
            
            # Load results for detailed analysis
            results_file = version_info['files']['results']
            if os.path.exists(results_file):
                results_df = pd.read_csv(results_file)
                
                comparison_row = {
                    'version_id': version_id,
                    'timestamp': version_info['timestamp'][:16],  # Remove seconds
                    'description': version_info['description'][:50],  # Truncate
                    'tags': ', '.join(version_info['tags']),
                    'total_providers': len(results_df),
                    'high_risk_count': len(results_df[results_df['risk_level'] == 'High']),
                    'high_risk_pct': len(results_df[results_df['risk_level'] == 'High']) / len(results_df) * 100,
                    'medium_risk_count': len(results_df[results_df['risk_level'] == 'Medium']),
                    'medium_risk_pct': len(results_df[results_df['risk_level'] == 'Medium']) / len(results_df) * 100,
                    'mean_risk_score': results_df['combined_risk_score'].mean(),
                    'max_risk_score': results_df['combined_risk_score'].max(),
                    'anomalies_detected': results_df['is_anomaly'].sum() if 'is_anomaly' in results_df.columns else 0,
                    'anomaly_rate': results_df['is_anomaly'].mean() * 100 if 'is_anomaly' in results_df.columns else 0
                }
                
                comparison_data.append(comparison_row)
        
        return pd.DataFrame(comparison_data)
    
    def get_version_details(self, version_id: str) -> Dict[str, Any]:
        """Get detailed information about a specific version."""
        if version_id not in self.versions:
            raise ValueError(f"Version {version_id} not found")
        
        return self.versions[version_id].copy()
    
    def list_versions(self, tags: List[str] = None) -> pd.DataFrame:
        """
        List all versions, optionally filtered by tags.
        
        Args:
            tags: Filter by these tags
            
        Returns:
            DataFrame with version summary
        """
        version_list = []
        
        for version_id, info in self.versions.items():
            # Filter by tags if specified
            if tags and not any(tag in info.get('tags', []) for tag in tags):
                continue
            
            version_summary = {
                'version_id': version_id,
                'timestamp': info['timestamp'][:16],
                'description': info['description'][:60],
                'tags': ', '.join(info.get('tags', [])),
                'providers': info.get('provider_count', 0),
                'high_risk': info.get('performance', {}).get('high_risk_count', 0),
                'config_hash': info['config_hash'][:8]
            }
            version_list.append(version_summary)
        
        # Sort by timestamp (newest first)
        df = pd.DataFrame(version_list)
        if not df.empty:
            df = df.sort_values('timestamp', ascending=False)
        
        return df
    
    def get_latest_version(self, tags: List[str] = None) -> Optional[str]:
        """Get the most recent version, optionally filtered by tags."""
        versions_df = self.list_versions(tags)
        if versions_df.empty:
            return None
        return versions_df.iloc[0]['version_id']
    
    def load_version_results(self, version_id: str) -> pd.DataFrame:
        """Load the results DataFrame for a specific version."""
        if version_id not in self.versions:
            raise ValueError(f"Version {version_id} not found")
        
        results_file = self.versions[version_id]['files']['results']
        if not os.path.exists(results_file):
            raise FileNotFoundError(f"Results file not found: {results_file}")
        
        return pd.read_csv(results_file)
    
    def delete_version(self, version_id: str) -> bool:
        """Delete a version and its associated files."""
        if version_id not in self.versions:
            return False
        
        version_info = self.versions[version_id]
        
        # Delete files
        for file_path in version_info['files'].values():
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
        
        # Remove from registry
        del self.versions[version_id]
        self._save_versions()
        
        logger.info(f"Version {version_id} deleted")
        return True
    
    def _calculate_performance_metrics(self, results_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate performance metrics for a results DataFrame."""
        metrics = {
            'total_providers': len(results_df),
            'high_risk_count': len(results_df[results_df['risk_level'] == 'High']),
            'medium_risk_count': len(results_df[results_df['risk_level'] == 'Medium']),
            'low_risk_count': len(results_df[results_df['risk_level'] == 'Low']),
            'mean_risk_score': float(results_df['combined_risk_score'].mean()),
            'median_risk_score': float(results_df['combined_risk_score'].median()),
            'max_risk_score': float(results_df['combined_risk_score'].max()),
            'min_risk_score': float(results_df['combined_risk_score'].min()),
            'std_risk_score': float(results_df['combined_risk_score'].std())
        }
        
        # Add anomaly metrics if available
        if 'is_anomaly' in results_df.columns:
            metrics.update({
                'anomalies_detected': int(results_df['is_anomaly'].sum()),
                'anomaly_rate': float(results_df['is_anomaly'].mean())
            })
        
        # Add pattern metrics if available
        if 'pattern_count' in results_df.columns:
            metrics.update({
                'providers_with_patterns': int((results_df['pattern_count'] > 0).sum()),
                'mean_patterns_per_provider': float(results_df['pattern_count'].mean()),
                'max_patterns_per_provider': int(results_df['pattern_count'].max())
            })
        
        return metrics
    
    def _hash_config(self, config: Dict[str, Any]) -> str:
        """Generate a hash for the configuration."""
        config_str = json.dumps(config, sort_keys=True, default=str)
        return hashlib.md5(config_str.encode()).hexdigest()
    
    def _load_versions(self) -> Dict[str, Any]:
        """Load version registry from file."""
        if os.path.exists(self.versions_file):
            with open(self.versions_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_versions(self) -> None:
        """Save version registry to file."""
        with open(self.versions_file, 'w') as f:
            json.dump(self.versions, f, indent=2, default=str)
    
    def _generate_version_report(self, version_id: str) -> None:
        """Generate a detailed report for a version."""
        version_info = self.versions[version_id]
        results_df = pd.read_csv(version_info['files']['results'])
        
        report_file = os.path.join(self.base_dir, "reports", f"{version_id}_report.txt")
        
        with open(report_file, 'w') as f:
            f.write(f"MODEL VERSION REPORT: {version_id}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Timestamp: {version_info['timestamp']}\n")
            f.write(f"Description: {version_info['description']}\n")
            f.write(f"Tags: {', '.join(version_info['tags'])}\n\n")
            
            # Performance metrics
            perf = version_info['performance']
            f.write("PERFORMANCE METRICS\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total Providers: {perf['total_providers']}\n")
            f.write(f"High Risk: {perf['high_risk_count']} ({perf['high_risk_count']/perf['total_providers']*100:.1f}%)\n")
            f.write(f"Medium Risk: {perf['medium_risk_count']} ({perf['medium_risk_count']/perf['total_providers']*100:.1f}%)\n")
            f.write(f"Low Risk: {perf['low_risk_count']} ({perf['low_risk_count']/perf['total_providers']*100:.1f}%)\n\n")
            
            f.write(f"Risk Score Statistics:\n")
            f.write(f"  Mean: {perf['mean_risk_score']:.2f}\n")
            f.write(f"  Median: {perf['median_risk_score']:.2f}\n")
            f.write(f"  Max: {perf['max_risk_score']:.2f}\n")
            f.write(f"  Std Dev: {perf['std_risk_score']:.2f}\n\n")
            
            if 'anomalies_detected' in perf:
                f.write(f"ML Anomalies: {perf['anomalies_detected']} ({perf['anomaly_rate']*100:.1f}%)\n\n")
            
            # Top 10 providers
            f.write("TOP 10 HIGHEST RISK PROVIDERS\n")
            f.write("-" * 30 + "\n")
            top_10 = results_df.nlargest(10, 'combined_risk_score')
            for i, (_, row) in enumerate(top_10.iterrows(), 1):
                f.write(f"{i:2d}. Provider {row['provider_id']}: {row['combined_risk_score']:.1f} ({row['risk_level']})\n")
        
        logger.info(f"Report generated: {report_file}")


# Convenience functions for easy use
def create_model_version(config: Dict[str, Any], 
                        results_df: pd.DataFrame,
                        description: str = "",
                        tags: List[str] = None,
                        feature_importance: Dict[str, float] = None) -> str:
    """Convenience function to create a new model version."""
    manager = ModelVersionManager()
    return manager.create_version(config, results_df, feature_importance, description, tags)


def compare_model_versions(version_ids: List[str]) -> pd.DataFrame:
    """Convenience function to compare model versions."""
    manager = ModelVersionManager()
    return manager.compare_versions(version_ids)


def list_model_versions(tags: List[str] = None) -> pd.DataFrame:
    """Convenience function to list model versions."""
    manager = ModelVersionManager()
    return manager.list_versions(tags)