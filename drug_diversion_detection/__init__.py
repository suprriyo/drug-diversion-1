"""
Drug Diversion Detection System

A modular machine learning pipeline for detecting potential drug diversion
activities in healthcare environments through behavioral pattern analysis.
"""

from .feature_engineering import FeatureEngineer

__version__ = "1.0.0"
__author__ = "Healthcare Analytics Team"

__all__ = [
    'FeatureEngineer'
]