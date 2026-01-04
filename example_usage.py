"""
Example Usage Script

This script demonstrates how to use the customer segmentation modules
with sample data. For the full analysis with the real dataset, use the
Jupyter notebook in notebooks/customer_segmentation.ipynb

PREREQUISITES:
- Install dependencies: pip install -r requirements.txt
- Run from project root: python example_usage.py
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys
sys.path.append('src')

from data_processing import clean_data, get_data_summary
from rfm_analysis import calculate_rfm, get_rfm_summary, normalize_rfm
from clustering import perform_clustering, analyze_clusters, assign_cluster_names


def create_sample_data(n_customers=100, n_transactions=500):
    """
    Create sample transaction data for demonstration.
    
    Parameters:
    -----------
    n_customers : int
        Number of unique customers
    n_transactions : int
        Number of transactions to generate
        
    Returns:
    --------
    pd.DataFrame
        Sample transaction data
    """
    np.random.seed(42)
    
    # Generate random transaction data
    customer_ids = np.random.randint(1000, 1000 + n_customers, n_transactions)
    quantities = np.random.randint(1, 20, n_transactions)
    unit_prices = np.random.uniform(2.0, 100.0, n_transactions)
    
    # Generate dates over the last year
    end_date = datetime(2021, 12, 9)
    start_date = end_date - timedelta(days=365)
    date_range = (end_date - start_date).days
    invoice_dates = [start_date + timedelta(days=np.random.randint(0, date_range)) 
                     for _ in range(n_transactions)]
    
    # Create DataFrame
    df = pd.DataFrame({
        'InvoiceNo': [f'INV{i:06d}' for i in range(n_transactions)],
        'StockCode': [f'PROD{np.random.randint(1, 100):03d}' for _ in range(n_transactions)],
        'Description': ['Sample Product' for _ in range(n_transactions)],
        'Quantity': quantities,
        'InvoiceDate': invoice_dates,
        'UnitPrice': unit_prices,
        'CustomerID': customer_ids,
        'Country': ['United Kingdom' for _ in range(n_transactions)]
    })
    
    # Calculate TotalAmount
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    
    return df


def main():
    """Main execution function"""
    print("="*80)
    print("CUSTOMER SEGMENTATION - DEMO WITH SAMPLE DATA")
    print("="*80)
    
    # Create sample data
    print("\n1. Creating sample data...")
    df = create_sample_data(n_customers=100, n_transactions=500)
    print(f"   Created {len(df)} transactions for {df['CustomerID'].nunique()} customers")
    
    # Get data summary
    print("\n2. Analyzing data...")
    summary = get_data_summary(df)
    print(f"   Total Revenue: £{summary['total_revenue']:,.2f}")
    print(f"   Average Transaction Value: £{summary['avg_transaction_value']:.2f}")
    print(f"   Date Range: {summary['date_range'][0].date()} to {summary['date_range'][1].date()}")
    
    # Calculate RFM metrics
    print("\n3. Calculating RFM metrics...")
    rfm = calculate_rfm(df)
    print(f"   Calculated RFM for {len(rfm)} customers")
    
    # Display RFM summary
    print("\n   RFM Summary Statistics:")
    rfm_summary = get_rfm_summary(rfm)
    print(rfm_summary[['mean', 'std', 'min', 'max']].round(2))
    
    # Normalize RFM
    print("\n4. Normalizing RFM metrics for clustering...")
    rfm_normalized, scaler = normalize_rfm(rfm[['CustomerID', 'Recency', 'Frequency', 'Monetary']])
    print("   ✓ RFM metrics normalized")
    
    # Perform clustering
    print("\n5. Performing K-means clustering...")
    n_clusters = 4
    cluster_labels, kmeans_model = perform_clustering(
        rfm_normalized[['Recency', 'Frequency', 'Monetary']],
        n_clusters=n_clusters
    )
    
    # Analyze clusters
    print("\n6. Analyzing customer segments...")
    cluster_summary = analyze_clusters(rfm, cluster_labels)
    
    # Assign cluster names
    rfm_clustered, cluster_names = assign_cluster_names(rfm, cluster_labels)
    
    print("\n7. Segment Distribution:")
    for cluster_id, name in sorted(cluster_names.items()):
        count = (rfm_clustered['Cluster'] == cluster_id).sum()
        pct = (count / len(rfm_clustered)) * 100
        avg_monetary = rfm_clustered[rfm_clustered['Cluster'] == cluster_id]['Monetary'].mean()
        print(f"   Cluster {cluster_id} - {name}:")
        print(f"      • {count} customers ({pct:.1f}%)")
        print(f"      • Average spend: £{avg_monetary:.2f}")
    
    print("\n" + "="*80)
    print("DEMO COMPLETE!")
    print("="*80)
    print("\nFor full analysis with real data, use: notebooks/customer_segmentation.ipynb")
    print("Download the dataset from: https://www.kaggle.com/datasets/vijayuv/onlineretail")
    print("="*80)


if __name__ == "__main__":
    main()
