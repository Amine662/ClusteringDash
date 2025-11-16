"""
AI Assistant Module - Generates automatic insights and summaries
"""
import os
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class AIAssistant:
    """AI-powered assistant for generating cluster insights"""
    
    def __init__(self, use_openai=False, api_key=None):
        self.use_openai = use_openai and OPENAI_AVAILABLE
        if self.use_openai and api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            self.client = None
    
    def generate_cluster_summary(self, cluster_id, profile, metrics, feature_names):
        """
        Generate a natural language summary of a cluster
        
        Parameters:
        -----------
        cluster_id : int
            Cluster identifier
        profile : dict
            Cluster profile with mean, std, etc.
        metrics : dict
            Overall clustering metrics
        feature_names : list
            Names of features
            
        Returns:
        --------
        summary : str
            Natural language summary
        """
        size = profile.get('size', 0)
        means = profile.get('mean', [])
        
        # Identify top features (highest and lowest values)
        if means and feature_names:
            feature_values = list(zip(feature_names, means))
            feature_values.sort(key=lambda x: x[1], reverse=True)
            
            top_features = feature_values[:3]
            bottom_features = feature_values[-3:]
            
            summary = f"**Cluster {cluster_id} Summary:**\n\n"
            summary += f"• **Size:** {size} data points ({size/metrics.get('n_clusters', 1):.1%} of total)\n\n"
            summary += f"• **Key Characteristics:**\n"
            
            for feat_name, feat_val in top_features:
                summary += f"  - High {feat_name}: {feat_val:.2f}\n"
            
            summary += f"\n• **Distinctive Traits:**\n"
            for feat_name, feat_val in bottom_features:
                summary += f"  - Low {feat_name}: {feat_val:.2f}\n"
            
            # Add interpretation
            summary += f"\n• **Interpretation:** "
            if size > 100:
                summary += "This is a large, well-represented segment. "
            elif size > 20:
                summary += "This is a medium-sized segment. "
            else:
                summary += "This is a niche segment. "
            
            summary += f"The cluster shows distinct patterns in {', '.join([f[0] for f in top_features[:2]])}."
            
        else:
            summary = f"**Cluster {cluster_id}:** {size} data points with distinct characteristics."
        
        return summary
    
    def generate_overall_insights(self, metrics, n_clusters, algorithm):
        """
        Generate overall insights about the clustering results
        
        Parameters:
        -----------
        metrics : dict
            Clustering metrics
        n_clusters : int
            Number of clusters
        algorithm : str
            Algorithm used
            
        Returns:
        --------
        insights : str
            Natural language insights
        """
        insights = f"## Overall Clustering Analysis\n\n"
        insights += f"**Algorithm:** {algorithm.upper()}\n\n"
        insights += f"**Number of Clusters:** {n_clusters}\n\n"
        
        # Silhouette score interpretation
        sil_score = metrics.get('silhouette_score', 0)
        if sil_score > 0.5:
            sil_quality = "excellent"
        elif sil_score > 0.3:
            sil_quality = "good"
        elif sil_score > 0.1:
            sil_quality = "fair"
        else:
            sil_quality = "poor"
        
        insights += f"**Silhouette Score:** {sil_score:.3f} ({sil_quality} separation)\n\n"
        
        # Davies-Bouldin interpretation
        db_score = metrics.get('davies_bouldin_score', float('inf'))
        if db_score < 0.5:
            db_quality = "excellent"
        elif db_score < 1.0:
            db_quality = "good"
        elif db_score < 2.0:
            db_quality = "fair"
        else:
            db_quality = "poor"
        
        insights += f"**Davies-Bouldin Index:** {db_score:.3f} ({db_quality} compactness)\n\n"
        
        # Stability
        stability = metrics.get('stability_score', 0)
        insights += f"**Stability Score:** {stability:.3f}\n\n"
        
        # Noise points
        n_noise = metrics.get('n_noise', 0)
        if n_noise > 0:
            insights += f"**Noise Points:** {n_noise} (outliers detected)\n\n"
        
        # Recommendations
        insights += "### Recommendations:\n\n"
        
        if sil_score < 0.3:
            insights += "• Consider trying different algorithms or adjusting hyperparameters\n"
            insights += "• The data might benefit from feature engineering or normalization\n"
        
        if stability < 0.5:
            insights += "• Cluster sizes are uneven - consider balancing or different k values\n"
        
        if n_noise > len(metrics.get('cluster_sizes', {})) * 10:
            insights += "• High number of noise points - consider preprocessing outliers\n"
        
        if not any([sil_score < 0.3, stability < 0.5, n_noise > 0]):
            insights += "• Clustering results look good! The segments are well-separated and stable.\n"
        
        return insights
    
    def generate_openai_summary(self, cluster_profiles, metrics, feature_names):
        """Generate summary using OpenAI API if available"""
        if not self.use_openai or not self.client:
            return None
        
        try:
            prompt = f"""Analyze the following clustering results and provide insights:

Number of clusters: {len(cluster_profiles)}
Metrics:
- Silhouette Score: {metrics.get('silhouette_score', 0):.3f}
- Davies-Bouldin Index: {metrics.get('davies_bouldin_score', 0):.3f}

Cluster sizes: {metrics.get('cluster_sizes', {})}

Features: {', '.join(feature_names[:10])}

Provide a brief analysis (2-3 sentences) of the clustering quality and business insights."""
            
            response = self.client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating OpenAI summary: {str(e)}"

