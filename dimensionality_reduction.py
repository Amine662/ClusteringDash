"""
Dimensionality Reduction Module - PCA, t-SNE, UMAP
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class DimensionalityReducer:
    """Handles dimensionality reduction for visualization"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.reducer = None
        self.embedding_ = None
        
    def fit_transform(self, X, method='pca', n_components=2, **params):
        """
        Reduce dimensionality of data
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Input data
        method : str
            Method: 'pca', 'tsne', 'umap'
        n_components : int
            Number of dimensions (2 or 3 for visualization)
        **params : dict
            Method-specific parameters
            
        Returns:
        --------
        embedding : array, shape (n_samples, n_components)
            Reduced dimensionality data
        """
        # Scale data
        X_scaled = self.scaler.fit_transform(X)
        
        method_normalized = method.lower().replace('-', '').replace('_', '')
        
        # Select and fit reducer
        if method_normalized == 'pca':
            random_state = params.get('random_state', 42)
            self.reducer = PCA(n_components=n_components, random_state=random_state)
            self.embedding_ = self.reducer.fit_transform(X_scaled)
            
        elif method_normalized == 'tsne':
            perplexity = params.get('perplexity', 30.0)
            learning_rate = params.get('learning_rate', 200.0)
            max_iter = params.get('max_iter', params.get('n_iter', 1000))  
            random_state = params.get('random_state', 42)
            
            # Adjust perplexity if too large for dataset size
            n_samples = X_scaled.shape[0]
            if perplexity >= n_samples:
                perplexity = max(1, n_samples - 1)
            
            # Set n_jobs=1 to avoid joblib/loky issues with physical core detection
            # Also set init='pca' for better initialization and stability
            self.reducer = TSNE(
                n_components=n_components,
                perplexity=perplexity,
                learning_rate=learning_rate,
                max_iter=max_iter,
                random_state=random_state,
                n_jobs=1,  # Disable parallelism to avoid joblib/loky errors
                init='pca'  # Use PCA initialization for better stability
            )
            self.embedding_ = self.reducer.fit_transform(X_scaled)
            
        elif method_normalized == 'umap':
            n_neighbors = params.get('n_neighbors', 15)
            min_dist = params.get('min_dist', 0.1)
            metric = params.get('metric', 'euclidean')
            random_state = params.get('random_state', 42)
            self.reducer = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                metric=metric,
                random_state=random_state
            )
            self.embedding_ = self.reducer.fit_transform(X_scaled)
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return self.embedding_
    
    def get_explained_variance(self):
        """Get explained variance ratio (for PCA)"""
        if hasattr(self.reducer, 'explained_variance_ratio_'):
            return self.reducer.explained_variance_ratio_
        return None

