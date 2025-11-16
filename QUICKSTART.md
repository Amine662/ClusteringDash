# 🚀 Quick Start Guide

## Quick Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the dashboard
streamlit run app.py
```

## Quick Usage

### Option 1: Use Sample Data

1. Run `streamlit run app.py`
2. In the sidebar, leave the "Upload CSV file" field empty
3. Configure your parameters (or keep default values)
4. Click "🚀 Run Analysis"

### Option 2: Use Your Own Data

1. Prepare a CSV file with your data
   - Make sure you have at least 2 numeric columns
   - Non-numeric columns will be automatically ignored

2. In the sidebar:
   - Click "Browse files" and select your CSV
   - Configure reduction and clustering parameters
   - Click "🚀 Run Analysis"

## Configuration Examples

### Recommended Configuration for Beginners

**Dimensionality Reduction:**
- Method: **PCA**
- Dimensions: **2D**

**Clustering:**
- Algorithm: **K-Means**
- Number of Clusters: **5**

### Configuration for Complex Data

**Dimensionality Reduction:**
- Method: **UMAP**
- Dimensions: **2D**
- N Neighbors: **15**
- Min Distance: **0.1**

**Clustering:**
- Algorithm: **DBSCAN**
- Epsilon: **0.5**
- Min Samples: **5**

### Configuration for 3D Visualization

**Dimensionality Reduction:**
- Method: **t-SNE**
- Dimensions: **3D**
- Perplexity: **30**
- Learning Rate: **200**

**Clustering:**
- Algorithm: **GMM**
- Number of Components: **4**

## Results Interpretation

### Key Metrics

1. **Silhouette Score** (ideal: > 0.5)
   - Measures cluster separation quality
   - Higher = better

2. **Davies-Bouldin Index** (ideal: < 0.5)
   - Measures cluster compactness
   - Lower = better

3. **Stability Score** (ideal: > 0.7)
   - Measures cluster size uniformity
   - Higher = more balanced clusters

### Visualizations

- **Main Chart**: Overview of clusters in reduced space
- **Heatmap**: Comparison of average features by cluster
- **Radar Chart**: Detailed profile of a specific cluster
- **Cluster Sizes**: Distribution of cluster sizes

## Optimization Tips

1. **If clusters are poorly separated:**
   - Try different reduction methods (PCA → t-SNE → UMAP)
   - Adjust the number of clusters
   - Try DBSCAN to automatically detect optimal number

2. **If too many points are marked as "noise":**
   - Reduce epsilon value (DBSCAN/OPTICS)
   - Increase min_samples
   - Preprocess data to remove outliers

3. **For better performance:**
   - Use PCA for large datasets (> 1000 points)
   - Use t-SNE for medium datasets (< 1000 points)
   - Use UMAP for a good speed/quality balance

## Common Issues

### "Error: Dataset must contain at least 2 numeric columns"
**Solution:** Verify that your CSV contains numeric columns

### "K-Medoids not available"
**Solution:** Install with `pip install scikit-learn-extra`

### Clusters don't display
**Solution:** 
- Verify that you clicked "Run Analysis"
- Verify that data is valid
- Try reducing the number of clusters

## Support

For more information, consult the complete [README.md](README.md).
