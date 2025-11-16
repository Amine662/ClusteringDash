"""
Scoring and Evaluation Module - Cluster quality metrics
"""
import numpy as np
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score
)
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class ClusterScorer:
    """Evaluates cluster quality using multiple metrics"""
    
    @staticmethod
    def calculate_all_metrics(X, labels):
        """
        Calculate all clustering metrics
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        labels : array, shape (n_samples,)
            Cluster labels
            
        Returns:
        --------
        metrics : dict
            Dictionary of metric names and values
        """
        metrics = {}
        
        # Filter out noise points (label = -1) for some metrics
        valid_mask = labels != -1
        if valid_mask.sum() < 2:
            return {
                'silhouette_score': 0.0,
                'davies_bouldin_score': float('inf'),
                'calinski_harabasz_score': 0.0,
                'n_clusters': 0,
                'n_noise': len(labels),
                'cluster_sizes': {},
                'stability_score': 0.0
            }
        
        X_valid = X[valid_mask]
        labels_valid = labels[valid_mask]
        
        n_clusters = len(set(labels_valid))
        
        if n_clusters < 2:
            metrics['silhouette_score'] = 0.0
            metrics['davies_bouldin_score'] = float('inf')
            metrics['calinski_harabasz_score'] = 0.0
        else:
            try:
                metrics['silhouette_score'] = silhouette_score(X_valid, labels_valid)
            except:
                metrics['silhouette_score'] = 0.0
                
            try:
                metrics['davies_bouldin_score'] = davies_bouldin_score(X_valid, labels_valid)
            except:
                metrics['davies_bouldin_score'] = float('inf')
                
            try:
                metrics['calinski_harabasz_score'] = calinski_harabasz_score(X_valid, labels_valid)
            except:
                metrics['calinski_harabasz_score'] = 0.0
        
        # Cluster statistics
        cluster_counts = Counter(labels)
        n_noise = cluster_counts.get(-1, 0)
        
        metrics['n_clusters'] = n_clusters
        metrics['n_noise'] = n_noise
        metrics['cluster_sizes'] = {k: v for k, v in cluster_counts.items() if k != -1}
        
        # Stability score (based on cluster size distribution)
        if len(metrics['cluster_sizes']) > 0:
            sizes = list(metrics['cluster_sizes'].values())
            # Lower variance in cluster sizes = higher stability
            size_variance = np.var(sizes)
            size_mean = np.mean(sizes)
            # Normalized stability (0-1 scale)
            metrics['stability_score'] = 1.0 / (1.0 + size_variance / (size_mean + 1e-6))
        else:
            metrics['stability_score'] = 0.0
        
        return metrics
    
    @staticmethod
    def get_cluster_profiles(X, labels, feature_names=None):
        """
        Generate profiles for each cluster
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        labels : array, shape (n_samples,)
            Cluster labels
        feature_names : list, optional
            Names of features
            
        Returns:
        --------
        profiles : dict
            Dictionary mapping cluster_id to profile dict
        """
        profiles = {}
        unique_labels = set(labels)
        unique_labels.discard(-1)  # Remove noise label
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        for cluster_id in unique_labels:
            mask = labels == cluster_id
            cluster_data = X[mask]
            
            profile = {
                'size': int(mask.sum()),
                'mean': cluster_data.mean(axis=0).tolist(),
                'std': cluster_data.std(axis=0).tolist(),
                'median': np.median(cluster_data, axis=0).tolist(),
                'feature_names': feature_names
            }
            
            profiles[int(cluster_id)] = profile
        
        return profiles

