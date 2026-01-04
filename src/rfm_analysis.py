"""
RFM Analysis Module

This module contains functions for calculating RFM (Recency, Frequency, Monetary) metrics
for customer segmentation.

RFM Analysis:
- Recency: How recently did the customer make a purchase?
- Frequency: How often do they purchase?
- Monetary: How much do they spend?
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def calculate_rfm(df, reference_date=None):
    """
    Calculate RFM (Recency, Frequency, Monetary) metrics for each customer.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Cleaned transaction data with columns: CustomerID, InvoiceDate, InvoiceNo, TotalAmount
    reference_date : datetime, optional
        Reference date for calculating recency. If None, uses the latest date in the dataset + 1 day
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with RFM metrics for each customer
    """
    print("\nCalculating RFM metrics...")
    
    # Set reference date (the date from which we calculate recency)
    if reference_date is None:
        reference_date = df['InvoiceDate'].max() + timedelta(days=1)
    else:
        reference_date = pd.to_datetime(reference_date)
    
    print(f"Reference date: {reference_date}")
    
    # Calculate RFM metrics
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
        'InvoiceNo': 'nunique',  # Frequency
        'TotalAmount': 'sum'  # Monetary
    }).reset_index()
    
    # Rename columns
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']
    
    # Sort by CustomerID
    rfm = rfm.sort_values('CustomerID').reset_index(drop=True)
    
    print(f"RFM metrics calculated for {len(rfm):,} customers")
    
    return rfm


def get_rfm_summary(rfm_df):
    """
    Generate summary statistics for RFM metrics.
    
    Parameters:
    -----------
    rfm_df : pd.DataFrame
        DataFrame with RFM metrics
        
    Returns:
    --------
    pd.DataFrame
        Summary statistics for each RFM metric
    """
    summary = rfm_df[['Recency', 'Frequency', 'Monetary']].describe()
    return summary


def create_rfm_scores(rfm_df, r_bins=5, f_bins=5, m_bins=5):
    """
    Create RFM scores by binning the metrics into quintiles (1-5).
    
    Lower recency is better (1 = most recent), while higher frequency and monetary are better (5 = best).
    
    Parameters:
    -----------
    rfm_df : pd.DataFrame
        DataFrame with RFM metrics
    r_bins : int, default=5
        Number of bins for Recency scoring
    f_bins : int, default=5
        Number of bins for Frequency scoring
    m_bins : int, default=5
        Number of bins for Monetary scoring
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional R_Score, F_Score, M_Score, and RFM_Score columns
    """
    rfm_scored = rfm_df.copy()
    
    # Recency: Lower is better (1 = most recent, 5 = least recent)
    # Note: duplicates='drop' handles cases where bin edges overlap due to duplicate values
    rfm_scored['R_Score'] = pd.qcut(rfm_scored['Recency'], q=r_bins, labels=[5, 4, 3, 2, 1], duplicates='drop')
    
    # Frequency: Higher is better (5 = most frequent, 1 = least frequent)
    rfm_scored['F_Score'] = pd.qcut(rfm_scored['Frequency'], q=f_bins, labels=[1, 2, 3, 4, 5], duplicates='drop')
    
    # Monetary: Higher is better (5 = highest spending, 1 = lowest spending)
    rfm_scored['M_Score'] = pd.qcut(rfm_scored['Monetary'], q=m_bins, labels=[1, 2, 3, 4, 5], duplicates='drop')
    
    # Convert to integer for easier manipulation
    rfm_scored['R_Score'] = rfm_scored['R_Score'].astype(int)
    rfm_scored['F_Score'] = rfm_scored['F_Score'].astype(int)
    rfm_scored['M_Score'] = rfm_scored['M_Score'].astype(int)
    
    # Create combined RFM score
    rfm_scored['RFM_Score'] = (rfm_scored['R_Score'].astype(str) + 
                                rfm_scored['F_Score'].astype(str) + 
                                rfm_scored['M_Score'].astype(str))
    
    return rfm_scored


def segment_customers_by_rfm(rfm_scored):
    """
    Segment customers based on their RFM scores into business-relevant categories.
    
    Parameters:
    -----------
    rfm_scored : pd.DataFrame
        DataFrame with RFM scores
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with additional Segment column
    """
    rfm_segmented = rfm_scored.copy()
    
    def assign_segment(row):
        """Assign customer segment based on RFM scores"""
        r, f, m = row['R_Score'], row['F_Score'], row['M_Score']
        
        # Champions: Best customers - recent, frequent, high spending
        if r >= 4 and f >= 4 and m >= 4:
            return 'Champions'
        
        # Loyal Customers: Regular buyers with good spending
        elif r >= 3 and f >= 4:
            return 'Loyal Customers'
        
        # Potential Loyalists: Recent customers with average frequency/spending
        elif r >= 4 and f >= 2 and m >= 2:
            return 'Potential Loyalists'
        
        # New Customers: Recent but haven't purchased much yet
        elif r >= 4 and f <= 2:
            return 'New Customers'
        
        # At Risk: Were good customers but haven't purchased recently
        elif r <= 2 and f >= 3 and m >= 3:
            return 'At Risk'
        
        # Can't Lose Them: Made big purchases but long ago
        elif r <= 2 and f >= 4 and m >= 4:
            return "Can't Lose Them"
        
        # Hibernating: Low recency, low frequency, but some monetary value
        elif r <= 2 and f <= 2 and m >= 2:
            return 'Hibernating'
        
        # Lost: Lowest scores across the board
        elif r <= 2 and f <= 2 and m <= 2:
            return 'Lost'
        
        # Need Attention: Middle of the road
        else:
            return 'Need Attention'
    
    rfm_segmented['Segment'] = rfm_segmented.apply(assign_segment, axis=1)
    
    return rfm_segmented


def normalize_rfm(rfm_df):
    """
    Normalize RFM metrics to a 0-1 scale for clustering.
    
    Note: Recency is inverted so that lower recency (more recent) becomes higher value.
    
    Parameters:
    -----------
    rfm_df : pd.DataFrame
        DataFrame with RFM metrics
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with normalized RFM metrics
    """
    from sklearn.preprocessing import StandardScaler
    
    rfm_normalized = rfm_df.copy()
    
    # Invert Recency so that more recent = higher value
    rfm_normalized['Recency'] = rfm_normalized['Recency'].max() - rfm_normalized['Recency']
    
    # Standardize the features
    scaler = StandardScaler()
    rfm_normalized[['Recency', 'Frequency', 'Monetary']] = scaler.fit_transform(
        rfm_normalized[['Recency', 'Frequency', 'Monetary']]
    )
    
    return rfm_normalized, scaler
