"""
AI Clustering & Insight Dashboard
Main Streamlit Application
"""
import streamlit as st
import pandas as pd
import numpy as np
from clustering_module import ClusteringEngine, KMEDOIDS_AVAILABLE
from dimensionality_reduction import DimensionalityReducer
from scoring_module import ClusterScorer
from visualization_utils import VisualizationEngine
from ai_assistant import AIAssistant
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Clustering Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_sample_data():
    """Generate sample dataset if no file is uploaded"""
    np.random.seed(42)
    n_samples = 500
    
    # Create synthetic customer data
    data = {
        'Age': np.random.normal(35, 12, n_samples).clip(18, 80),
        'Annual_Income': np.random.normal(50000, 15000, n_samples).clip(20000, 100000),
        'Spending_Score': np.random.normal(50, 20, n_samples).clip(1, 100),
        'Purchase_Frequency': np.random.poisson(5, n_samples),
        'Avg_Transaction_Value': np.random.normal(100, 30, n_samples).clip(10, 500),
        'Loyalty_Score': np.random.normal(60, 15, n_samples).clip(0, 100),
        'Product_Category_Diversity': np.random.poisson(3, n_samples).clip(1, 10),
        'Days_Since_Last_Purchase': np.random.exponential(30, n_samples).clip(0, 365)
    }
    
    return pd.DataFrame(data)


def main():
    st.markdown('<p class="main-header">🤖 AI Clustering & Insight Dashboard</p>', unsafe_allow_html=True)
    
    # Sidebar - File upload and settings
    with st.sidebar:
        st.header("📁 Data Input")
        
        uploaded_file = st.file_uploader(
            "Upload CSV file",
            type=['csv'],
            help="Upload your dataset. If no file is uploaded, a sample dataset will be used."
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ Loaded {len(df)} rows, {len(df.columns)} columns")
            except Exception as e:
                st.error(f"Error loading file: {e}")
                df = load_sample_data()
                st.info("Using sample data instead")
        else:
            df = load_sample_data()
            st.info("Using sample dataset")
        
        st.divider()
        
        st.header("⚙️ Configuration")
        
        # Dimensionality Reduction Settings
        st.subheader("Dimensionality Reduction")
        reduction_method = st.selectbox(
            "Method",
            ['PCA', 't-SNE', 'UMAP'],
            help="Choose dimensionality reduction technique"
        )
        
        n_dimensions = st.selectbox(
            "Dimensions",
            [2, 3],
            help="2D or 3D visualization"
        )
        
        # Reduction-specific parameters
        if reduction_method == 't-SNE':
            perplexity = st.slider("Perplexity", 5.0, 50.0, 30.0, 1.0)
            learning_rate = st.slider("Learning Rate", 10.0, 1000.0, 200.0, 10.0)
            reduction_params = {
                'perplexity': perplexity,
                'learning_rate': learning_rate
            }
        elif reduction_method == 'UMAP':
            n_neighbors = st.slider("N Neighbors", 5, 50, 15, 1)
            min_dist = st.slider("Min Distance", 0.0, 1.0, 0.1, 0.05)
            reduction_params = {
                'n_neighbors': n_neighbors,
                'min_dist': min_dist
            }
        else:
            reduction_params = {}
        
        st.divider()
        
        # Clustering Settings
        st.subheader("Clustering Algorithm")
        algorithm_options = ['K-Means', 'DBSCAN', 'GMM', 'OPTICS']
        if KMEDOIDS_AVAILABLE:
            algorithm_options.append('K-Medoids')
        algorithm = st.selectbox(
            "Algorithm",
            algorithm_options,
            help="Choose clustering algorithm"
        )
        
        # Algorithm-specific parameters
        if algorithm == 'K-Means':
            n_clusters = st.slider("Number of Clusters (k)", 2, 20, 5, 1)
            clustering_params = {'n_clusters': n_clusters}
        elif algorithm == 'DBSCAN':
            use_reduced = st.checkbox("Use reduced data for clustering", value=True, 
                                     help="Recommended: Use dimensionality-reduced data for better results")
            # Adjust default epsilon range based on whether using reduced data
            if use_reduced:
                eps = st.slider("Epsilon (eps)", 0.1, 10.0, 1.0, 0.1,
                               help="For reduced data, try values between 0.5-3.0")
            else:
                eps = st.slider("Epsilon (eps)", 0.1, 5.0, 0.5, 0.1)
            min_samples = st.slider("Min Samples", 2, 20, 5, 1)
            clustering_params = {'eps': eps, 'min_samples': min_samples, 'use_reduced': use_reduced}
        elif algorithm == 'GMM':
            n_components = st.slider("Number of Components", 2, 20, 5, 1)
            clustering_params = {'n_components': n_components}
        elif algorithm == 'OPTICS':
            use_reduced = st.checkbox("Use reduced data for clustering", value=True,
                                     help="Recommended: Use dimensionality-reduced data for better results")
            min_samples = st.slider("Min Samples", 2, 20, 5, 1)
            max_eps = st.slider("Max Epsilon", 0.5, 10.0, 5.0, 0.5)
            clustering_params = {'min_samples': min_samples, 'max_eps': max_eps, 'use_reduced': use_reduced}
        elif algorithm == 'K-Medoids':
            n_clusters = st.slider("Number of Clusters (k)", 2, 20, 5, 1)
            clustering_params = {'n_clusters': n_clusters}
        
        st.divider()
        
        # AI Assistant Settings
        st.subheader("🤖 AI Assistant")
        use_ai = st.checkbox("Enable AI Insights", value=True)
        use_openai = st.checkbox("Use OpenAI API (requires API key)", value=False)
        
        if use_openai:
            api_key = st.text_input("OpenAI API Key", type="password", help="Enter your OpenAI API key")
        else:
            api_key = None
        
        st.divider()
        
        # Run button
        run_analysis = st.button("🚀 Run Analysis", type="primary", use_container_width=True)
    
    # Main content area
    if run_analysis:
        try:
            with st.spinner("Processing data..."):
                # Prepare data
                numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                
                if len(numeric_cols) < 2:
                    st.error("❌ Dataset must contain at least 2 numeric columns")
                    return
                
                X = df[numeric_cols].values
                feature_names = numeric_cols
                
                # Dimensionality Reduction
                reducer = DimensionalityReducer()
                embedding = reducer.fit_transform(
                    X,
                    method=reduction_method.lower(),
                    n_components=n_dimensions,
                    **reduction_params
                )
                
                # Clustering
                clustering_engine = ClusteringEngine()
                
                # For DBSCAN and OPTICS, use reduced data if option is enabled
                use_reduced_data = clustering_params.get('use_reduced', False)
                if use_reduced_data and algorithm.upper() in ['DBSCAN', 'OPTICS']:
                    clustering_data = embedding
                else:
                    clustering_data = X
                
                # Remove use_reduced from params before passing to fit_predict
                clustering_params_clean = {k: v for k, v in clustering_params.items() if k != 'use_reduced'}
                
                labels = clustering_engine.fit_predict(
                    clustering_data,
                    algorithm=algorithm.lower().replace('-', ''),
                    use_reduced_data=use_reduced_data and algorithm.upper() in ['DBSCAN', 'OPTICS'],
                    **clustering_params_clean
                )
                
                # Scoring (use original data for scoring, not reduced)
                scorer = ClusterScorer()
                metrics = scorer.calculate_all_metrics(X, labels)
                cluster_profiles = scorer.get_cluster_profiles(X, labels, feature_names)
                
                # Warning if too many noise points
                if metrics['n_noise'] > len(labels) * 0.5:
                    noise_pct = metrics['n_noise']/len(labels)*100
                    st.warning(f"⚠️ {metrics['n_noise']} points ({noise_pct:.1f}%) are classified as noise.")
                    if algorithm.upper() == 'DBSCAN':
                        st.info("💡 **Suggestions for DBSCAN:**\n"
                               "- Increase epsilon (try 1.0, 1.5, 2.0, or higher)\n"
                               "- Decrease min_samples (try 3 or 4)\n"
                               "- Make sure 'Use reduced data' is checked\n"
                               "- Or try K-Means or GMM instead")
                    elif algorithm.upper() == 'OPTICS':
                        st.info("💡 **Suggestions for OPTICS:**\n"
                               "- Increase max_eps\n"
                               "- Decrease min_samples\n"
                               "- Make sure 'Use reduced data' is checked\n"
                               "- Or try K-Means or GMM instead")
                
                # AI Assistant
                ai_assistant = AIAssistant(use_openai=use_openai, api_key=api_key)
            
            # Display Results
            st.success("✅ Analysis Complete!")
            
            # Metrics Row
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Silhouette Score", f"{metrics['silhouette_score']:.3f}")
            with col2:
                db_score = metrics['davies_bouldin_score']
                if db_score == float('inf') or np.isinf(db_score):
                    st.metric("Davies-Bouldin Index", "∞")
                else:
                    st.metric("Davies-Bouldin Index", f"{db_score:.3f}")
            with col3:
                st.metric("Number of Clusters", metrics['n_clusters'])
            with col4:
                st.metric("Noise Points", metrics['n_noise'])
            
            st.divider()
            
            # Visualizations
            viz_engine = VisualizationEngine()
            
            # Main visualization (show even if no clusters, to see the data)
            if n_dimensions == 2:
                title = f"{reduction_method} - {algorithm} Clustering"
                if metrics['n_clusters'] == 0:
                    title += " (All points marked as noise)"
                fig = viz_engine.plot_2d_clusters(embedding, labels, title=title)
            else:
                title = f"{reduction_method} - {algorithm} Clustering"
                if metrics['n_clusters'] == 0:
                    title += " (All points marked as noise)"
                fig = viz_engine.plot_3d_clusters(embedding, labels, title=title)
            
            st.plotly_chart(fig, width='stretch')
            
            if metrics['n_clusters'] == 0:
                st.info("📊 No clusters detected. Adjust parameters or try a different algorithm.")
            
            # Additional visualizations (only if we have clusters)
            if metrics['n_clusters'] > 0:
                col1, col2 = st.columns(2)
                
                with col1:
                    if cluster_profiles:
                        fig_heatmap = viz_engine.plot_heatmap(cluster_profiles, feature_names)
                        if fig_heatmap:
                            st.plotly_chart(fig_heatmap, width='stretch')
                
                with col2:
                    if metrics['cluster_sizes']:
                        fig_sizes = viz_engine.plot_cluster_sizes(metrics['cluster_sizes'])
                        if fig_sizes:
                            st.plotly_chart(fig_sizes, width='stretch')
            
            st.divider()
            
            # Detailed Metrics Table
            st.subheader("📊 Detailed Metrics")
            
            # Handle inf values for Arrow compatibility
            db_score = metrics['davies_bouldin_score']
            if db_score == float('inf') or np.isinf(db_score):
                db_score_str = "∞ (infinite)"
                db_score_val = None
            else:
                db_score_str = f"{db_score:.4f}"
                db_score_val = float(db_score)
            
            # Convert all values to strings for Arrow compatibility
            metrics_df = pd.DataFrame({
                'Metric': [
                    'Silhouette Score',
                    'Davies-Bouldin Index',
                    'Calinski-Harabasz Score',
                    'Stability Score',
                    'Number of Clusters',
                    'Noise Points'
                ],
                'Value': [
                    f"{metrics['silhouette_score']:.4f}",
                    db_score_str,
                    f"{metrics['calinski_harabasz_score']:.2f}",
                    f"{metrics['stability_score']:.4f}",
                    str(int(metrics['n_clusters'])),  # Convert to string
                    str(int(metrics['n_noise']))  # Convert to string
                ],
                'Interpretation': [
                    'Higher is better (max 1.0)',
                    'Lower is better',
                    'Higher is better',
                    'Higher is better (max 1.0)',
                    'Number of detected clusters',
                    'Outliers/noise points'
                ]
            })
            
            st.dataframe(metrics_df, width='stretch', hide_index=True)
            
            st.divider()
            
            # Cluster Profiles
            st.subheader("🔍 Cluster Profiles")
            
            if cluster_profiles:
                cluster_tabs = st.tabs([f"Cluster {cid}" for cid in sorted(cluster_profiles.keys())])
                
                for idx, (cluster_id, profile) in enumerate(sorted(cluster_profiles.items())):
                    with cluster_tabs[idx]:
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            # Profile table
                            profile_df = pd.DataFrame({
                                'Feature': profile['feature_names'],
                                'Mean': [f"{m:.2f}" for m in profile['mean']],
                                'Std': [f"{s:.2f}" for s in profile['std']],
                                'Median': [f"{m:.2f}" for m in profile['median']]
                            })
                            st.dataframe(profile_df, width='stretch', hide_index=True)
                        
                        with col2:
                            # Radar chart
                            if len(profile['feature_names']) >= 3:
                                fig_radar = viz_engine.plot_radar_chart(
                                    cluster_profiles, profile['feature_names'], cluster_id
                                )
                                if fig_radar:
                                    st.plotly_chart(fig_radar, width='stretch')
                        
                        # AI Summary
                        if use_ai:
                            st.markdown("---")
                            st.markdown("### 🤖 AI Insights")
                            summary = ai_assistant.generate_cluster_summary(
                                cluster_id, profile, metrics, feature_names
                            )
                            st.markdown(summary)
            
            st.divider()
            
            # Overall AI Insights
            if use_ai:
                st.subheader("💡 Overall AI Insights")
                overall_insights = ai_assistant.generate_overall_insights(
                    metrics, metrics['n_clusters'], algorithm
                )
                st.markdown(overall_insights)
                
                if use_openai and api_key:
                    st.markdown("---")
                    st.markdown("### 🌐 OpenAI Enhanced Analysis")
                    openai_summary = ai_assistant.generate_openai_summary(
                        cluster_profiles, metrics, feature_names
                    )
                    if openai_summary:
                        st.info(openai_summary)
            
            # Download Results
            st.divider()
            st.subheader("💾 Export Results")
            
            # Add cluster labels to original dataframe
            df_with_clusters = df.copy()
            df_with_clusters['Cluster'] = labels
            
            csv = df_with_clusters.to_csv(index=False)
            st.download_button(
                label="📥 Download Results (CSV)",
                data=csv,
                file_name="clustering_results.csv",
                mime="text/csv"
            )
            
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            st.exception(e)
    
    else:
        # Welcome screen
        st.markdown("""
        ## Welcome to the AI Clustering & Insight Dashboard! 🎉
        
        This dashboard allows you to:
        
        - 📊 **Explore** any dataset with interactive visualizations
        - 🔍 **Cluster** data using multiple algorithms (K-Means, DBSCAN, GMM, OPTICS, K-Medoids)
        - 📉 **Reduce dimensions** using PCA, t-SNE, or UMAP
        - 📈 **Evaluate** clustering quality with multiple metrics
        - 🤖 **Get AI insights** and automatic recommendations
        
        ### Getting Started:
        
        1. **Upload your dataset** (CSV format) in the sidebar, or use the sample data
        2. **Configure** dimensionality reduction and clustering parameters
        3. **Click "Run Analysis"** to see results
        4. **Explore** the visualizations and AI-generated insights
        
        ### Features:
        
        - ✅ Multiple clustering algorithms with adjustable hyperparameters
        - ✅ Interactive 2D/3D visualizations
        - ✅ Comprehensive scoring metrics (Silhouette, Davies-Bouldin, etc.)
        - ✅ Cluster profile analysis with radar charts
        - ✅ AI-powered insights and recommendations
        - ✅ Export results to CSV
        
        **Ready to start?** Configure your settings in the sidebar and click "Run Analysis"!
        """)
        
        # Show sample data preview
        st.subheader("📋 Sample Data Preview")
        sample_df = load_sample_data()
        st.dataframe(sample_df.head(10), width='stretch')
        st.caption(f"Sample dataset: {len(sample_df)} rows, {len(sample_df.columns)} columns")


if __name__ == "__main__":
    main()

