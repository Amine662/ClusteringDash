"""
Clustering Module - Implements multiple clustering algorithms
"""
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, OPTICS
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

try:
    from sklearn_extra.cluster import KMedoids
    KMEDOIDS_AVAILABLE = True
except ImportError:
    KMEDOIDS_AVAILABLE = False


class ClusteringEngine:
    """Main clustering engine supporting multiple algorithms"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = None
        self.labels_ = None
        self.n_clusters_ = 0
        
    def fit_predict(self, X, algorithm='kmeans', use_reduced_data=False, **params):
        """
        Fit clustering algorithm and return labels
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        algorithm : str
            Algorithm name: 'kmeans', 'dbscan', 'gmm', 'optics', 'kmedoids'
        use_reduced_data : bool
            If True, use X directly without scaling (for already reduced data)
        **params : dict
            Algorithm-specific parameters
            
        Returns:
        --------
        labels : array, shape (n_samples,)
            Cluster labels
        """
        # Scale data (unless using already reduced data)
        if use_reduced_data:
            X_scaled = X
        else:
            X_scaled = self.scaler.fit_transform(X)
        
        # Select and fit algorithm
        if algorithm.lower() == 'kmeans':
            n_clusters = params.get('n_clusters', 3)
            random_state = params.get('random_state', 42)
            self.model = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
            self.labels_ = self.model.fit_predict(X_scaled)
            self.n_clusters_ = n_clusters
            
        elif algorithm.lower() == 'dbscan':
            eps = params.get('eps', None)
            min_samples = params.get('min_samples', 5)
            
            # Auto-suggest epsilon if not provided (using k-distance graph)
            if eps is None:
                from sklearn.neighbors import NearestNeighbors
                nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_scaled)
                distances, indices = nbrs.kneighbors(X_scaled)
                distances = np.sort(distances, axis=0)
                distances = distances[:, min_samples-1]
                # Use the elbow point or median distance
                eps = np.percentile(distances, 50)  # Median as default
                if eps < 0.1:
                    eps = 0.5  # Fallback for very small values
            
            self.model = DBSCAN(eps=eps, min_samples=min_samples)
            self.labels_ = self.model.fit_predict(X_scaled)
            self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
            
        elif algorithm.lower() == 'gmm':
            n_components = params.get('n_components', 3)
            random_state = params.get('random_state', 42)
            self.model = GaussianMixture(n_components=n_components, random_state=random_state)
            self.model.fit(X_scaled)
            self.labels_ = self.model.predict(X_scaled)
            self.n_clusters_ = n_components
            
        elif algorithm.lower() == 'optics':
            min_samples = params.get('min_samples', 5)
            max_eps = params.get('max_eps', np.inf)
            self.model = OPTICS(min_samples=min_samples, max_eps=max_eps)
            self.labels_ = self.model.fit_predict(X_scaled)
            self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
            
        elif algorithm.lower() == 'kmedoids':
            if not KMEDOIDS_AVAILABLE:
                raise ImportError("K-Medoids requires scikit-learn-extra. Install it with: pip install scikit-learn-extra")
            n_clusters = params.get('n_clusters', 3)
            random_state = params.get('random_state', 42)
            method = params.get('method', 'pam')
            self.model = KMedoids(n_clusters=n_clusters, random_state=random_state, method=method)
            self.labels_ = self.model.fit_predict(X_scaled)
            self.n_clusters_ = n_clusters
            
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        
        return self.labels_
    
    def get_cluster_centers(self):
        """Get cluster centers if available"""
        if hasattr(self.model, 'cluster_centers_'):
            return self.scaler.inverse_transform(self.model.cluster_centers_)
        return None
    
    def get_model_params(self):
        """Get model parameters"""
        if self.model is None:
            return {}
        return self.model.get_params()

