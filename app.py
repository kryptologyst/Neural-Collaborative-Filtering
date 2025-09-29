"""
Streamlit Web UI for Neural Collaborative Filtering
=================================================

A modern web interface for interacting with the NCF recommendation system.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch
import json
from pathlib import Path
import sys

# Add the current directory to Python path to import our modules
sys.path.append(str(Path(__file__).parent))

# Import our NCF implementation
from ncf_models import GMF, MLP, NeuMF, Config, MockDatabase, NCFTrainer, create_data_loaders

# Page configuration
st.set_page_config(
    page_title="Neural Collaborative Filtering",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #667eea;
    }
    .recommendation-card {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_mock_data():
    """Load mock data for the demo"""
    db = MockDatabase(num_users=1000, num_items=500)
    return db.get_data()

@st.cache_data
def get_user_stats(df):
    """Get user interaction statistics"""
    user_stats = df.groupby('user_id').agg({
        'item_id': 'count',
        'rating': ['mean', 'std']
    }).round(2)
    user_stats.columns = ['num_interactions', 'avg_rating', 'rating_std']
    return user_stats

@st.cache_data
def get_item_stats(df):
    """Get item interaction statistics"""
    item_stats = df.groupby('item_id').agg({
        'user_id': 'count',
        'rating': ['mean', 'std']
    }).round(2)
    item_stats.columns = ['num_users', 'avg_rating', 'rating_std']
    return item_stats

def main():
    # Header
    st.markdown('<h1 class="main-header">🧠 Neural Collaborative Filtering</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Select Model Type",
        ["GMF", "MLP", "NeuMF"],
        help="Choose the Neural Collaborative Filtering model architecture"
    )
    
    # Hyperparameters
    st.sidebar.subheader("Model Parameters")
    embedding_dim = st.sidebar.slider("Embedding Dimension", 16, 128, 64)
    learning_rate = st.sidebar.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001)
    epochs = st.sidebar.slider("Training Epochs", 5, 50, 20)
    batch_size = st.sidebar.selectbox("Batch Size", [64, 128, 256, 512], index=2)
    
    # Load data
    with st.spinner("Loading mock data..."):
        df = load_mock_data()
        user_stats = get_user_stats(df)
        item_stats = get_item_stats(df)
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🎯 Recommendations", "📈 Model Training", "🔍 Analysis"])
    
    with tab1:
        st.header("Data Overview")
        
        # Data statistics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Users", df['user_id'].nunique())
        with col2:
            st.metric("Total Items", df['item_id'].nunique())
        with col3:
            st.metric("Total Interactions", len(df))
        with col4:
            st.metric("Avg Rating", f"{df['rating'].mean():.2f}")
        
        # Data visualizations
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Rating Distribution")
            rating_counts = df['rating'].value_counts().sort_index()
            fig_rating = px.bar(
                x=rating_counts.index, 
                y=rating_counts.values,
                title="Rating Distribution",
                labels={'x': 'Rating', 'y': 'Count'}
            )
            st.plotly_chart(fig_rating, use_container_width=True)
        
        with col2:
            st.subheader("User Interaction Count")
            interaction_counts = user_stats['num_interactions'].value_counts().sort_index()
            fig_interactions = px.histogram(
                x=interaction_counts.index,
                y=interaction_counts.values,
                title="User Interaction Distribution",
                labels={'x': 'Number of Interactions', 'y': 'Number of Users'}
            )
            st.plotly_chart(fig_interactions, use_container_width=True)
        
        # Top items
        st.subheader("Most Popular Items")
        top_items = item_stats.nlargest(10, 'num_users')
        fig_top_items = px.bar(
            top_items,
            x=top_items.index,
            y='num_users',
            title="Top 10 Most Popular Items",
            labels={'x': 'Item ID', 'y': 'Number of Users'}
        )
        st.plotly_chart(fig_top_items, use_container_width=True)
    
    with tab2:
        st.header("Get Recommendations")
        
        # User selection
        user_id = st.selectbox(
            "Select User ID",
            options=sorted(df['user_id'].unique()),
            help="Choose a user to get recommendations for"
        )
        
        # Show user's current interactions
        user_items = df[df['user_id'] == user_id]
        st.subheader(f"User {user_id}'s Current Interactions")
        st.write(f"User has interacted with {len(user_items)} items")
        
        if len(user_items) > 0:
            st.dataframe(user_items[['item_id', 'rating']].head(10))
        
        # Recommendation button
        if st.button("Generate Recommendations", type="primary"):
            with st.spinner("Training model and generating recommendations..."):
                # Create config
                config = Config(
                    embedding_dim=embedding_dim,
                    learning_rate=learning_rate,
                    epochs=epochs,
                    batch_size=batch_size
                )
                
                # Prepare data
                num_users = df['user_id'].nunique()
                num_items = df['item_id'].nunique()
                train_loader, test_loader = create_data_loaders(df, config)
                
                # Initialize model
                if model_type == "GMF":
                    model = GMF(num_users, num_items, config)
                elif model_type == "MLP":
                    model = MLP(num_users, num_items, config)
                else:
                    model = NeuMF(num_users, num_items, config)
                
                # Train model
                trainer = NCFTrainer(model, config)
                for epoch in range(config.epochs):
                    trainer.train_epoch(train_loader)
                
                # Generate recommendations
                model.eval()
                user_tensor = torch.tensor([user_id], dtype=torch.long)
                
                # Get scores for all items
                all_items = torch.arange(num_items, dtype=torch.long)
                user_repeated = user_tensor.repeat(num_items)
                
                with torch.no_grad():
                    scores = model(user_repeated, all_items).squeeze().numpy()
                
                # Create recommendations dataframe
                recommendations = pd.DataFrame({
                    'item_id': range(num_items),
                    'score': scores
                })
                
                # Remove items user already interacted with
                user_item_ids = user_items['item_id'].values
                recommendations = recommendations[~recommendations['item_id'].isin(user_item_ids)]
                
                # Get top recommendations
                top_recommendations = recommendations.nlargest(10, 'score')
                
                st.subheader(f"Top 10 Recommendations for User {user_id}")
                
                for idx, row in top_recommendations.iterrows():
                    with st.container():
                        st.markdown(f"""
                        <div class="recommendation-card">
                            <strong>Item {row['item_id']}</strong><br>
                            Recommendation Score: {row['score']:.4f}
                        </div>
                        """, unsafe_allow_html=True)
    
    with tab3:
        st.header("Model Training")
        
        # Training configuration
        st.subheader("Training Configuration")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**Model Type:** {model_type}")
            st.write(f"**Embedding Dimension:** {embedding_dim}")
            st.write(f"**Learning Rate:** {learning_rate}")
        with col2:
            st.write(f"**Epochs:** {epochs}")
            st.write(f"**Batch Size:** {batch_size}")
        
        # Train all models for comparison
        if st.button("Train All Models for Comparison", type="primary"):
            with st.spinner("Training all models..."):
                config = Config(
                    embedding_dim=embedding_dim,
                    learning_rate=learning_rate,
                    epochs=epochs,
                    batch_size=batch_size
                )
                
                num_users = df['user_id'].nunique()
                num_items = df['item_id'].nunique()
                train_loader, test_loader = create_data_loaders(df, config)
                
                models = {
                    'GMF': GMF(num_users, num_items, config),
                    'MLP': MLP(num_users, num_items, config),
                    'NeuMF': NeuMF(num_users, num_items, config)
                }
                
                results = {}
                progress_bar = st.progress(0)
                
                for i, (model_name, model) in enumerate(models.items()):
                    st.write(f"Training {model_name}...")
                    trainer = NCFTrainer(model, config)
                    
                    # Training loop
                    for epoch in range(config.epochs):
                        trainer.train_epoch(train_loader)
                    
                    # Evaluation
                    metrics = trainer.evaluate(test_loader)
                    results[model_name] = metrics
                    
                    progress_bar.progress((i + 1) / len(models))
                
                # Display results
                st.subheader("Model Comparison Results")
                
                results_df = pd.DataFrame(results).T
                st.dataframe(results_df.round(4))
                
                # Visualization
                fig = make_subplots(
                    rows=1, cols=3,
                    subplot_titles=list(results_df.columns),
                    specs=[[{"type": "bar"}, {"type": "bar"}, {"type": "bar"}]]
                )
                
                for i, metric in enumerate(results_df.columns):
                    fig.add_trace(
                        go.Bar(
                            x=results_df.index,
                            y=results_df[metric],
                            name=metric,
                            showlegend=False
                        ),
                        row=1, col=i+1
                    )
                
                fig.update_layout(height=400, title_text="Model Performance Comparison")
                st.plotly_chart(fig, use_container_width=True)
    
    with tab4:
        st.header("Data Analysis")
        
        # User analysis
        st.subheader("User Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**User Statistics**")
            st.dataframe(user_stats.describe().round(2))
        
        with col2:
            st.write("**Top Active Users**")
            top_users = user_stats.nlargest(10, 'num_interactions')
            st.dataframe(top_users)
        
        # Item analysis
        st.subheader("Item Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Item Statistics**")
            st.dataframe(item_stats.describe().round(2))
        
        with col2:
            st.write("**Highest Rated Items**")
            top_rated = item_stats.nlargest(10, 'avg_rating')
            st.dataframe(top_rated)
        
        # Correlation analysis
        st.subheader("Rating Correlation Analysis")
        
        # Sample data for correlation
        sample_df = df.sample(min(1000, len(df)))
        
        fig_corr = px.scatter(
            sample_df,
            x='user_id',
            y='item_id',
            color='rating',
            title="User-Item Rating Heatmap (Sample)",
            labels={'user_id': 'User ID', 'item_id': 'Item ID'}
        )
        st.plotly_chart(fig_corr, use_container_width=True)

if __name__ == "__main__":
    main()
