"""
Clustering Module

This module contains functions for performing K-means clustering on customer data
and analyzing the resulting segments.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def find_optimal_clusters(data, max_clusters=10, random_state=42):
    """
    Find the optimal number of clusters using the elbow method and silhouette score.
    
    Parameters:
    -----------
    data : pd.DataFrame or np.ndarray
        Normalized RFM data for clustering
    max_clusters : int, default=10
        Maximum number of clusters to test
    random_state : int, default=42
        Random state for reproducibility
        
    Returns:
    --------
    dict
        Dictionary containing inertias and silhouette scores for each k
    """
    print(f"\nFinding optimal number of clusters (testing 2 to {max_clusters})...")
    
    inertias = []
    silhouette_scores = []
    K_range = range(2, max_clusters + 1)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(data)
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(data, kmeans.labels_))
        print(f"k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette Score={silhouette_scores[-1]:.3f}")
    
    return {
        'k_values': list(K_range),
        'inertias': inertias,
        'silhouette_scores': silhouette_scores
    }


def plot_elbow_curve(optimization_results):
    """
    Plot the elbow curve and silhouette scores to help determine optimal k.
    
    Parameters:
    -----------
    optimization_results : dict
        Dictionary from find_optimal_clusters function
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure object containing the plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Elbow curve
    axes[0].plot(optimization_results['k_values'], 
                 optimization_results['inertias'], 
                 'bo-', linewidth=2, markersize=8)
    axes[0].set_xlabel('Number of Clusters (k)', fontsize=12)
    axes[0].set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
    axes[0].set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    
    # Silhouette scores
    axes[1].plot(optimization_results['k_values'], 
                 optimization_results['silhouette_scores'], 
                 'go-', linewidth=2, markersize=8)
    axes[1].set_xlabel('Number of Clusters (k)', fontsize=12)
    axes[1].set_ylabel('Silhouette Score', fontsize=12)
    axes[1].set_title('Silhouette Score by Number of Clusters', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


def perform_clustering(data, n_clusters=4, random_state=42):
    """
    Perform K-means clustering on the data.
    
    Parameters:
    -----------
    data : pd.DataFrame or np.ndarray
        Normalized RFM data for clustering
    n_clusters : int, default=4
        Number of clusters to create
    random_state : int, default=42
        Random state for reproducibility
        
    Returns:
    --------
    tuple
        (cluster_labels, kmeans_model)
    """
    print(f"\nPerforming K-means clustering with {n_clusters} clusters...")
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(data)
    
    # Calculate silhouette score
    sil_score = silhouette_score(data, cluster_labels)
    print(f"Silhouette Score: {sil_score:.3f}")
    print(f"Inertia: {kmeans.inertia_:.2f}")
    
    return cluster_labels, kmeans


def analyze_clusters(rfm_df, cluster_labels):
    """
    Analyze the characteristics of each cluster.
    
    Parameters:
    -----------
    rfm_df : pd.DataFrame
        Original RFM dataframe (non-normalized)
    cluster_labels : np.ndarray
        Cluster assignments for each customer
        
    Returns:
    --------
    pd.DataFrame
        Summary statistics for each cluster
    """
    # Add cluster labels to the dataframe
    rfm_clustered = rfm_df.copy()
    rfm_clustered['Cluster'] = cluster_labels
    
    # Calculate statistics for each cluster
    cluster_summary = rfm_clustered.groupby('Cluster').agg({
        'Recency': ['mean', 'median', 'min', 'max'],
        'Frequency': ['mean', 'median', 'min', 'max'],
        'Monetary': ['mean', 'median', 'min', 'max'],
        'CustomerID': 'count'
    }).round(2)
    
    cluster_summary.columns = ['_'.join(col).strip() for col in cluster_summary.columns.values]
    cluster_summary.rename(columns={'CustomerID_count': 'Customer_Count'}, inplace=True)
    
    print("\nCluster Summary:")
    print(cluster_summary)
    
    return cluster_summary


def assign_cluster_names(rfm_df, cluster_labels):
    """
    Assign meaningful names to clusters based on their RFM characteristics.
    
    Parameters:
    -----------
    rfm_df : pd.DataFrame
        Original RFM dataframe (non-normalized)
    cluster_labels : np.ndarray
        Cluster assignments for each customer
        
    Returns:
    --------
    pd.DataFrame
        DataFrame with cluster labels and names
    """
    rfm_clustered = rfm_df.copy()
    rfm_clustered['Cluster'] = cluster_labels
    
    # Calculate mean values for each cluster to determine characteristics
    cluster_means = rfm_clustered.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    
    # Normalize to rank clusters
    cluster_means['Recency_Rank'] = cluster_means['Recency'].rank(ascending=True)  # Lower is better
    cluster_means['Frequency_Rank'] = cluster_means['Frequency'].rank(ascending=False)  # Higher is better
    cluster_means['Monetary_Rank'] = cluster_means['Monetary'].rank(ascending=False)  # Higher is better
    
    # Assign names based on characteristics
    # Note: This is a simplified naming logic designed for 3-5 clusters
    # For production use, consider more sophisticated segmentation rules
    cluster_names = {}
    for cluster in cluster_means.index:
        r_rank = cluster_means.loc[cluster, 'Recency_Rank']
        f_rank = cluster_means.loc[cluster, 'Frequency_Rank']
        m_rank = cluster_means.loc[cluster, 'Monetary_Rank']
        avg_rank = (r_rank + f_rank + m_rank) / 3
        
        if avg_rank <= 1.5:
            cluster_names[cluster] = 'Champions'
        elif avg_rank <= 2.5:
            cluster_names[cluster] = 'Loyal Customers'
        elif r_rank <= 2:
            cluster_names[cluster] = 'Potential Loyalists'
        elif r_rank >= 3:
            cluster_names[cluster] = 'At Risk / Lost'
        else:
            cluster_names[cluster] = 'Need Attention'
    
    rfm_clustered['Cluster_Name'] = rfm_clustered['Cluster'].map(cluster_names)
    
    return rfm_clustered, cluster_names


def get_segment_insights(rfm_clustered):
    """
    Generate business insights for each customer segment.
    
    Parameters:
    -----------
    rfm_clustered : pd.DataFrame
        DataFrame with cluster assignments and names
        
    Returns:
    --------
    dict
        Dictionary with insights and recommendations for each segment
    """
    insights = {
        'Champions': {
            'description': 'Best customers: Recent, frequent, high-value purchases',
            'characteristics': 'Low recency, high frequency, high monetary value',
            'strategy': 'Reward them, ask for reviews/referrals, engage with exclusive offers',
            'marketing': 'Early access to new products, VIP treatment, loyalty rewards'
        },
        'Loyal Customers': {
            'description': 'Consistent, reliable customers with regular purchases',
            'characteristics': 'Good recency and frequency, solid monetary value',
            'strategy': 'Upsell higher value products, encourage reviews and referrals',
            'marketing': 'Member benefits, product recommendations, special discounts'
        },
        'Potential Loyalists': {
            'description': 'Recent customers showing promise',
            'characteristics': 'Recent purchases, moderate frequency and monetary value',
            'strategy': 'Build relationships, offer membership programs, personalized recommendations',
            'marketing': 'Welcome campaigns, educational content, incentives to purchase again'
        },
        'At Risk / Lost': {
            'description': 'Previously valuable customers who have stopped engaging',
            'characteristics': 'High recency (long time since last purchase)',
            'strategy': 'Re-engagement campaigns, win-back offers, gather feedback',
            'marketing': 'Survey campaigns, special comeback offers, reminder emails'
        },
        'Need Attention': {
            'description': 'Customers with mixed signals requiring analysis',
            'characteristics': 'Middle-range metrics across RFM',
            'strategy': 'Analyze behavior patterns, targeted campaigns based on specific needs',
            'marketing': 'Personalized offers based on past behavior, limited-time promotions'
        }
    }
    
    return insights


def visualize_clusters_3d(rfm_df, cluster_labels):
    """
    Create a 3D scatter plot of clusters in RFM space.
    
    Parameters:
    -----------
    rfm_df : pd.DataFrame
        Original RFM dataframe (non-normalized)
    cluster_labels : np.ndarray
        Cluster assignments for each customer
        
    Returns:
    --------
    matplotlib.figure.Figure
        3D scatter plot figure
    """
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(rfm_df['Recency'], 
                        rfm_df['Frequency'], 
                        rfm_df['Monetary'],
                        c=cluster_labels, 
                        cmap='viridis', 
                        s=50, 
                        alpha=0.6,
                        edgecolors='w',
                        linewidth=0.5)
    
    ax.set_xlabel('Recency (Days)', fontsize=11, labelpad=10)
    ax.set_ylabel('Frequency (Purchases)', fontsize=11, labelpad=10)
    ax.set_zlabel('Monetary (Total Spend)', fontsize=11, labelpad=10)
    ax.set_title('Customer Segments in RFM Space', fontsize=14, fontweight='bold', pad=20)
    
    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label('Cluster', fontsize=11)
    
    return fig


def plot_cluster_distributions(rfm_clustered):
    """
    Plot distributions of RFM metrics for each cluster.
    
    Parameters:
    -----------
    rfm_clustered : pd.DataFrame
        DataFrame with cluster assignments
        
    Returns:
    --------
    matplotlib.figure.Figure
        Figure with distribution plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Cluster size distribution
    cluster_counts = rfm_clustered['Cluster'].value_counts().sort_index()
    axes[0, 0].bar(cluster_counts.index, cluster_counts.values, color='skyblue', edgecolor='black')
    axes[0, 0].set_xlabel('Cluster', fontsize=11)
    axes[0, 0].set_ylabel('Number of Customers', fontsize=11)
    axes[0, 0].set_title('Customer Distribution by Cluster', fontsize=13, fontweight='bold')
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Recency by cluster
    rfm_clustered.boxplot(column='Recency', by='Cluster', ax=axes[0, 1])
    axes[0, 1].set_title('Recency by Cluster', fontsize=13, fontweight='bold')
    axes[0, 1].set_xlabel('Cluster', fontsize=11)
    axes[0, 1].set_ylabel('Recency (Days)', fontsize=11)
    plt.sca(axes[0, 1])
    plt.xticks(rotation=0)
    
    # Frequency by cluster
    rfm_clustered.boxplot(column='Frequency', by='Cluster', ax=axes[1, 0])
    axes[1, 0].set_title('Frequency by Cluster', fontsize=13, fontweight='bold')
    axes[1, 0].set_xlabel('Cluster', fontsize=11)
    axes[1, 0].set_ylabel('Frequency (Purchases)', fontsize=11)
    plt.sca(axes[1, 0])
    plt.xticks(rotation=0)
    
    # Monetary by cluster
    rfm_clustered.boxplot(column='Monetary', by='Cluster', ax=axes[1, 1])
    axes[1, 1].set_title('Monetary by Cluster', fontsize=13, fontweight='bold')
    axes[1, 1].set_xlabel('Cluster', fontsize=11)
    axes[1, 1].set_ylabel('Monetary (Total Spend)', fontsize=11)
    plt.sca(axes[1, 1])
    plt.xticks(rotation=0)
    
    # Remove the automatic title
    fig.suptitle('')
    plt.tight_layout()
    
    return fig
