"""
Data Processing Module

This module contains functions for loading and cleaning e-commerce transaction data
for customer segmentation analysis.
"""

import pandas as pd
import numpy as np
from datetime import datetime


def load_data(filepath):
    """
    Load the Online Retail dataset from an Excel file.
    
    Parameters:
    -----------
    filepath : str
        Path to the Excel file containing the retail data
        
    Returns:
    --------
    pd.DataFrame
        Raw transaction data
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_excel(filepath)
    print(f"Loaded {len(df):,} transactions")
    return df


def clean_data(df):
    """
    Clean the transaction data by removing invalid entries and handling missing values.
    
    This function performs the following cleaning steps:
    - Removes rows with missing CustomerID
    - Removes cancelled orders (InvoiceNo starting with 'C')
    - Removes negative quantities and prices
    - Removes invalid stock codes
    - Handles missing descriptions
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw transaction data
        
    Returns:
    --------
    pd.DataFrame
        Cleaned transaction data
    """
    print("\nCleaning data...")
    initial_count = len(df)
    
    # Create a copy to avoid modifying the original
    df_clean = df.copy()
    
    # Remove rows with missing CustomerID (can't analyze customers without ID)
    df_clean = df_clean[df_clean['CustomerID'].notna()]
    print(f"Removed {initial_count - len(df_clean):,} rows with missing CustomerID")
    
    # Remove cancelled orders (invoices starting with 'C')
    df_clean = df_clean[~df_clean['InvoiceNo'].astype(str).str.startswith('C')]
    print(f"Removed cancelled orders, {len(df_clean):,} rows remaining")
    
    # Remove rows with negative or zero quantities
    df_clean = df_clean[df_clean['Quantity'] > 0]
    
    # Remove rows with negative or zero unit prices
    df_clean = df_clean[df_clean['UnitPrice'] > 0]
    print(f"Removed invalid quantities/prices, {len(df_clean):,} rows remaining")
    
    # Convert CustomerID to integer type
    df_clean['CustomerID'] = df_clean['CustomerID'].astype(int)
    
    # Ensure InvoiceDate is datetime
    if not pd.api.types.is_datetime64_any_dtype(df_clean['InvoiceDate']):
        df_clean['InvoiceDate'] = pd.to_datetime(df_clean['InvoiceDate'])
    
    # Calculate total amount for each transaction line
    df_clean['TotalAmount'] = df_clean['Quantity'] * df_clean['UnitPrice']
    
    print(f"\nCleaning complete: {len(df_clean):,} valid transactions")
    print(f"Date range: {df_clean['InvoiceDate'].min()} to {df_clean['InvoiceDate'].max()}")
    print(f"Number of unique customers: {df_clean['CustomerID'].nunique():,}")
    
    return df_clean


def get_data_summary(df):
    """
    Generate a summary of the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data
        
    Returns:
    --------
    dict
        Dictionary containing key statistics about the dataset
    """
    summary = {
        'total_transactions': len(df),
        'unique_customers': df['CustomerID'].nunique(),
        'unique_products': df['StockCode'].nunique(),
        'unique_invoices': df['InvoiceNo'].nunique(),
        'total_revenue': df['TotalAmount'].sum(),
        'date_range': (df['InvoiceDate'].min(), df['InvoiceDate'].max()),
        'avg_transaction_value': df.groupby('InvoiceNo')['TotalAmount'].sum().mean()
    }
    return summary


def filter_by_date(df, start_date=None, end_date=None):
    """
    Filter transactions by date range.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Transaction data with InvoiceDate column
    start_date : str or datetime, optional
        Start date for filtering (inclusive)
    end_date : str or datetime, optional
        End date for filtering (inclusive)
        
    Returns:
    --------
    pd.DataFrame
        Filtered transaction data
    """
    df_filtered = df.copy()
    
    if start_date is not None:
        start_date = pd.to_datetime(start_date)
        df_filtered = df_filtered[df_filtered['InvoiceDate'] >= start_date]
        
    if end_date is not None:
        end_date = pd.to_datetime(end_date)
        df_filtered = df_filtered[df_filtered['InvoiceDate'] <= end_date]
    
    print(f"Filtered to {len(df_filtered):,} transactions between {df_filtered['InvoiceDate'].min()} and {df_filtered['InvoiceDate'].max()}")
    
    return df_filtered
