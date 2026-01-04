"""
Customer Segmentation Package

This package provides utilities for customer segmentation analysis using RFM metrics
and K-means clustering.
"""

__version__ = "1.0.0"
__author__ = "Neil Schroeder"

from . import data_processing
from . import rfm_analysis
from . import clustering

__all__ = ['data_processing', 'rfm_analysis', 'clustering']
