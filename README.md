# 🤖 AI Clustering & Insight Dashboard

An intelligent interactive dashboard for exploring, segmenting, and visualizing data using advanced clustering algorithms and dimensionality reduction techniques.

## ✨ Features

### 🔍 Clustering
- **K-Means**: Partitioning-based clustering with k clusters
- **DBSCAN**: Density-based cluster detection with variable density and outlier detection
- **GMM (Gaussian Mixture Model)**: Probabilistic cluster modeling
- **OPTICS**: DBSCAN extension for variable density clusters
- **K-Medoids**: Robust version of K-Means using medoids

### 📉 Dimensionality Reduction
- **PCA**: Principal Component Analysis
- **t-SNE**: t-Distributed Stochastic Neighbor Embedding
- **UMAP**: Uniform Manifold Approximation and Projection

### 📊 Interactive Visualizations
- 2D/3D cluster visualizations with Plotly
- Feature heatmaps by cluster
- Radar charts for cluster profiles
- Cluster size graphs
- Metrics comparison

### 📈 Evaluation Metrics
- **Silhouette Score**: Measure of cluster separation
- **Davies-Bouldin Index**: Measure of cluster compactness
- **Calinski-Harabasz Score**: Inter/intra-cluster variance ratio
- **Stability Score**: Measure of cluster size stability

### 🤖 AI Assistant
- Automatic cluster profile summaries
- Recommendations based on metrics
- Overall results analysis
- Optional OpenAI API (GPT) support

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip

### Installing Dependencies

```bash
pip install -r requirements.txt
```

## 📖 Usage

### Launching the Dashboard

```bash
streamlit run app.py
```

The dashboard will automatically open in your browser at `http://localhost:8501`.

### Usage Steps

1. **Load Data**
   - Upload a CSV file in the sidebar
   - Or use the provided sample dataset

2. **Configure Dimensionality Reduction**
   - Select the method (PCA, t-SNE, UMAP)
   - Choose 2D or 3D
   - Adjust hyperparameters according to the method

3. **Configure Clustering**
   - Select the algorithm
   - Adjust hyperparameters (k, epsilon, min_samples, etc.)

4. **Run Analysis**
   - Click "🚀 Run Analysis"
   - Explore results and visualizations

5. **View AI Insights**
   - Analyze automatic summaries
   - Review recommendations

6. **Export Results**
   - Download data with cluster labels

## 📁 Project Structure

```
ClusteringDash/
├── app.py                      # Main Streamlit application
├── clustering_module.py        # Clustering module
├── dimensionality_reduction.py # Dimensionality reduction module
├── scoring_module.py           # Cluster evaluation module
├── visualization_utils.py      # Visualization utilities
├── ai_assistant.py             # AI assistant for insights
├── requirements.txt            # Python dependencies
└── README.md                   # Documentation
```

## 🎯 Usage Examples

### Customer Dataset
- Customer segmentation
- Purchase behavior analysis
- Market segment detection

### Transaction Dataset
- Fraud detection
- Transaction pattern analysis
- Product grouping

### Employee Dataset
- HR segmentation
- Performance analysis
- Skill groups

## ⚙️ OpenAI Configuration (Optional)

To use the AI assistant with OpenAI GPT:

1. Create an account on [OpenAI](https://platform.openai.com/)
2. Generate an API key
3. Check "Use OpenAI API" in the sidebar
4. Enter your API key

**Note:** The assistant also works without OpenAI with automatic local analyses.

## 📊 Metrics Interpretation

### Silhouette Score
- **> 0.5**: Excellent separation
- **0.3 - 0.5**: Good separation
- **0.1 - 0.3**: Acceptable separation
- **< 0.1**: Poor separation

### Davies-Bouldin Index
- **< 0.5**: Excellent compactness
- **0.5 - 1.0**: Good compactness
- **1.0 - 2.0**: Acceptable compactness
- **> 2.0**: Poor compactness

## 🔧 Customization

### Adding a New Clustering Algorithm

1. Add the implementation in `clustering_module.py`
2. Add the option in the selectbox of `app.py`
3. Add specific parameters in the sidebar

### Adding a New Metric

1. Implement the metric in `scoring_module.py`
2. Add it to the `calculate_all_metrics` function
3. Display it in the main dashboard

## 🐛 Troubleshooting

### Error: "No module named 'sklearn_extra'"
```bash
pip install scikit-learn-extra
```

### Error: "No module named 'umap'"
```bash
pip install umap-learn
```

### Clusters don't display correctly
- Verify that your dataset contains at least 2 numeric columns
- Try normalizing your data
- Adjust clustering hyperparameters

## 📝 Notes

- The sample dataset is randomly generated on each load
- Results may vary slightly based on random parameters
- For reproducible results, use fixed `random_state` values

## 🤝 Contributing

Contributions are welcome! Feel free to open an issue or pull request.

## 📄 License

This project is provided for educational and demonstration purposes.

## 🙏 Acknowledgments

- Streamlit for the dashboard framework
- Plotly for interactive visualizations
- scikit-learn for clustering algorithms
- UMAP for advanced dimensionality reduction
