 # A template that all other patterns follow

from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
import logging
from typing import Dict, Any, Set, Tuple

logger = logging.getLogger(__name__)


class PatternDetector(ABC):   # ABC means Abstract Base Class. it is a special type of class in Python that cannot be instantiated directly.
    
    # Abstract base class for all pattern detection algorithms.
    
    
    
    def __init__(self, name: str, config: Dict[str, Any] = None):
        
        self.name = name
        self.config = config or {}
        self.results: Dict[str, Any] = {}
        
    @abstractmethod                                          # Enforce that subclasses must implement this method, if not then it will raise an error. @abstractmethod is a decorator from abc module.Its job is to mark the method as abstract.So,Python knows: “Any subclass must implement this method.”
    def detect_pattern(self, data: Dict[str, pd.DataFrame], 
                      controlled_substances: Set[str]) -> pd.DataFrame:
       
        pass
    
    def calculate_percentile_threshold(self, values: pd.Series, 
                                     percentile: float) -> float:
        
        if values.empty:
            return 0.0
            
        
        clean_values = values.dropna()
        
        if clean_values.empty:
            return 0.0
            
        threshold = np.percentile(clean_values, percentile)
        logger.debug(f"{self.name}: {percentile}th percentile threshold = {threshold}")
        
        return threshold
    
    def flag_providers(self, provider_metrics: pd.DataFrame, 
                      metric_column: str, threshold: float,
                      flag_column: str = None) -> pd.DataFrame:
       
        if flag_column is None:
            flag_column = f"{metric_column}_flag"
            
        provider_metrics = provider_metrics.copy()
        provider_metrics[flag_column] = (
            provider_metrics[metric_column] > threshold
        ).astype(int)
        
        flagged_count = provider_metrics[flag_column].sum()
        total_count = len(provider_metrics)
        
        logger.info(f"{self.name}: Flagged {flagged_count}/{total_count} providers "
                   f"({flagged_count/total_count*100:.1f}%) above threshold {threshold}")
        
        return provider_metrics
    
    def get_results_summary(self) -> Dict[str, Any]:
       
        return self.results.copy()