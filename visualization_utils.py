"""
Visualization Utilities - Plotly charts for dashboard
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd


class VisualizationEngine:
    """Creates interactive visualizations for clustering results"""
    
    @staticmethod
    def plot_2d_clusters(embedding, labels, title="2D Cluster Visualization"):
        """Create 2D scatter plot with clusters"""
        df = pd.DataFrame({
            'x': embedding[:, 0],
            'y': embedding[:, 1],
            'cluster': labels
        })
        
        fig = px.scatter(
            df, x='x', y='y', color='cluster',
            title=title,
            labels={'x': 'Dimension 1', 'y': 'Dimension 2'},
            color_continuous_scale='Viridis'
        )
        fig.update_traces(marker=dict(size=8, opacity=0.7))
        fig.update_layout(height=600)
        return fig
    
    @staticmethod
    def plot_3d_clusters(embedding, labels, title="3D Cluster Visualization"):
        """Create 3D scatter plot with clusters"""
        df = pd.DataFrame({
            'x': embedding[:, 0],
            'y': embedding[:, 1],
            'z': embedding[:, 2],
            'cluster': labels
        })
        
        fig = px.scatter_3d(
            df, x='x', y='y', z='z', color='cluster',
            title=title,
            labels={'x': 'Dimension 1', 'y': 'Dimension 2', 'z': 'Dimension 3'},
            color_continuous_scale='Viridis'
        )
        fig.update_traces(marker=dict(size=5, opacity=0.7))
        fig.update_layout(height=700)
        return fig
    
    @staticmethod
    def plot_radar_chart(cluster_profiles, feature_names, cluster_id):
        """Create radar chart for cluster profile"""
        if cluster_id not in cluster_profiles:
            return None
        
        profile = cluster_profiles[cluster_id]
        means = profile['mean']
        
        # Normalize values for better visualization
        means_norm = np.array(means)
        if means_norm.max() > means_norm.min():
            means_norm = (means_norm - means_norm.min()) / (means_norm.max() - means_norm.min())
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatterpolar(
            r=list(means_norm) + [means_norm[0]],  # Close the loop
            theta=feature_names + [feature_names[0]],
            fill='toself',
            name=f'Cluster {cluster_id}',
            line=dict(color='blue')
        ))
        
        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title=f"Cluster {cluster_id} Profile (Normalized)",
            height=500
        )
        
        return fig
    
    @staticmethod
    def plot_heatmap(cluster_profiles, feature_names):
        """Create heatmap of cluster means"""
        if not cluster_profiles:
            return None
        
        # Build matrix: rows = clusters, columns = features
        cluster_ids = sorted(cluster_profiles.keys())
        matrix = []
        
        for cid in cluster_ids:
            profile = cluster_profiles[cid]
            matrix.append(profile['mean'])
        
        # Normalize by feature (column)
        matrix = np.array(matrix)
        matrix_norm = (matrix - matrix.min(axis=0)) / (matrix.max(axis=0) - matrix.min(axis=0) + 1e-6)
        
        fig = go.Figure(data=go.Heatmap(
            z=matrix_norm,
            x=feature_names,
            y=[f'Cluster {cid}' for cid in cluster_ids],
            colorscale='Viridis',
            text=matrix.round(2),
            texttemplate='%{text}',
            textfont={"size": 10}
        ))
        
        fig.update_layout(
            title="Cluster Feature Heatmap (Normalized)",
            height=400,
            xaxis_title="Features",
            yaxis_title="Clusters"
        )
        
        return fig
    
    @staticmethod
    def plot_cluster_sizes(cluster_sizes):
        """Create bar chart of cluster sizes"""
        if not cluster_sizes:
            return None
        
        clusters = [f'Cluster {k}' for k in sorted(cluster_sizes.keys())]
        sizes = [cluster_sizes[k] for k in sorted(cluster_sizes.keys())]
        
        fig = go.Figure(data=[
            go.Bar(x=clusters, y=sizes, marker_color='steelblue')
        ])
        
        fig.update_layout(
            title="Cluster Sizes",
            xaxis_title="Cluster",
            yaxis_title="Number of Points",
            height=400
        )
        
        return fig
    
    @staticmethod
    def plot_metrics_comparison(metrics_dict):
        """Create comparison chart of metrics across different runs"""
        if not metrics_dict:
            return None
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Silhouette Score', 'Davies-Bouldin Index', 
                          'Calinski-Harabasz Score', 'Stability Score'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "bar"}, {"type": "bar"}]]
        )
        
        configs = list(metrics_dict.keys())
        
        # Silhouette Score (higher is better)
        sil_scores = [metrics_dict[c].get('silhouette_score', 0) for c in configs]
        fig.add_trace(go.Bar(x=configs, y=sil_scores, name='Silhouette'), row=1, col=1)
        
        # Davies-Bouldin (lower is better)
        db_scores = [metrics_dict[c].get('davies_bouldin_score', float('inf')) for c in configs]
        fig.add_trace(go.Bar(x=configs, y=db_scores, name='Davies-Bouldin'), row=1, col=2)
        
        # Calinski-Harabasz (higher is better)
        ch_scores = [metrics_dict[c].get('calinski_harabasz_score', 0) for c in configs]
        fig.add_trace(go.Bar(x=configs, y=ch_scores, name='Calinski-Harabasz'), row=2, col=1)
        
        # Stability (higher is better)
        stab_scores = [metrics_dict[c].get('stability_score', 0) for c in configs]
        fig.add_trace(go.Bar(x=configs, y=stab_scores, name='Stability'), row=2, col=2)
        
        fig.update_layout(height=600, showlegend=False, title_text="Metrics Comparison")
        
        return fig

