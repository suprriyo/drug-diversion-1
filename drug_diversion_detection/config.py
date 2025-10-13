"""
Configuration module for drug diversion detection system.

Provides default configuration settings and parameter management.
"""

import logging
from pathlib import Path
from typing import Dict, Any


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Default configuration
DEFAULT_CONFIG = {
    'data_paths': {
        'data_directory': 'output'
    },
    'pattern_thresholds': {
        'high_volume_percentile': 98,
        'late_night_percentile': 98,
        'cancelled_order_percentile': 95,
        'excessive_waste_percentile': 95
    },
    'model_params': {
        'n_estimators': 100,
        'contamination': 0.05,
        'random_state': 42
    },
    'output_settings': {
        'results_directory': 'results',
        'top_providers_count': 20
    }
}


def get_config() -> Dict[str, Any]:
    """
    Get default configuration settings.
    
    Returns:
        Dictionary containing configuration parameters
    """
    return DEFAULT_CONFIG.copy()


def setup_logging(level: str = 'INFO') -> None:
    """
    Setup logging configuration.
    
    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR)
    """
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.getLogger().setLevel(numeric_level)