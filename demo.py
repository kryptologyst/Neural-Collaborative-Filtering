#!/usr/bin/env python3
"""
Demo script for Neural Collaborative Filtering
=============================================

This script demonstrates the key features of the NCF implementation.
"""

import torch
import pandas as pd
import numpy as np
from ncf_models import (
    Config, MockDatabase, GMF, MLP, NeuMF, 
    NCFTrainer, create_data_loaders
)

def print_header(title):
    """Print a formatted header"""
    print("\n" + "="*60)
    print(f" {title}")
    print("="*60)

def demo_data_generation():
    """Demonstrate mock data generation"""
    print_header("DATA GENERATION DEMO")
    
    print("Generating mock database with 100 users and 50 items...")
    db = MockDatabase(num_users=100, num_items=50)
    df = db.get_data()
    
    print(f"✅ Generated {len(df)} interactions")
    print(f"✅ {df['user_id'].nunique()} unique users")
    print(f"✅ {df['item_id'].nunique()} unique items")
    print(f"✅ Average rating: {df['rating'].mean():.2f}")
    
    print("\nSample data:")
    print(df.head())
    
    return df

def demo_model_comparison(df):
    """Demonstrate model comparison"""
    print_header("MODEL COMPARISON DEMO")
    
    # Configuration
    config = Config(
        embedding_dim=32,
        epochs=5,
        batch_size=64,
        learning_rate=0.001
    )
    
    # Prepare data
    num_users = df['user_id'].nunique()
    num_items = df['item_id'].nunique()
    train_loader, test_loader = create_data_loaders(df, config)
    
    print(f"Training on {num_users} users and {num_items} items")
    print(f"Configuration: {config.embedding_dim}D embeddings, {config.epochs} epochs")
    
    # Test different models
    models = {
        'GMF': GMF(num_users, num_items, config),
        'MLP': MLP(num_users, num_items, config),
        'NeuMF': NeuMF(num_users, num_items, config)
    }
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\n🔄 Training {model_name}...")
        
        trainer = NCFTrainer(model, config)
        
        # Training
        for epoch in range(config.epochs):
            loss = trainer.train_epoch(train_loader)
            if epoch % 2 == 0:
                print(f"  Epoch {epoch+1}: Loss = {loss:.4f}")
        
        # Evaluation
        metrics = trainer.evaluate(test_loader)
        results[model_name] = metrics
        
        print(f"✅ {model_name} Results:")
        for metric, value in metrics.items():
            print(f"    {metric}: {value:.4f}")
    
    # Summary
    print("\n📊 MODEL COMPARISON SUMMARY:")
    results_df = pd.DataFrame(results).T
    print(results_df.round(4))
    
    return results_df

def demo_recommendations(df, results_df):
    """Demonstrate recommendation generation"""
    print_header("RECOMMENDATION DEMO")
    
    # Use the best performing model
    best_model = results_df['accuracy'].idxmax()
    print(f"Using {best_model} model for recommendations")
    
    # Configuration
    config = Config(embedding_dim=32, epochs=5, batch_size=64)
    num_users = df['user_id'].nunique()
    num_items = df['item_id'].nunique()
    train_loader, test_loader = create_data_loaders(df, config)
    
    # Initialize and train model
    if best_model == 'GMF':
        model = GMF(num_users, num_items, config)
    elif best_model == 'MLP':
        model = MLP(num_users, num_items, config)
    else:
        model = NeuMF(num_users, num_items, config)
    
    trainer = NCFTrainer(model, config)
    for epoch in range(config.epochs):
        trainer.train_epoch(train_loader)
    
    # Generate recommendations for a sample user
    sample_user = df['user_id'].iloc[0]
    user_items = df[df['user_id'] == sample_user]['item_id'].values
    
    print(f"\nGenerating recommendations for User {sample_user}")
    print(f"User has interacted with {len(user_items)} items: {user_items[:5]}...")
    
    # Get recommendations
    model.eval()
    user_tensor = torch.tensor([sample_user], dtype=torch.long)
    all_items = torch.arange(num_items, dtype=torch.long)
    user_repeated = user_tensor.repeat(num_items)
    
    with torch.no_grad():
        scores = model(user_repeated, all_items).squeeze().numpy()
    
    # Create recommendations
    recommendations = pd.DataFrame({
        'item_id': range(num_items),
        'score': scores
    })
    
    # Remove items user already interacted with
    recommendations = recommendations[~recommendations['item_id'].isin(user_items)]
    top_recommendations = recommendations.nlargest(5, 'score')
    
    print(f"\n🎯 TOP 5 RECOMMENDATIONS:")
    for idx, row in top_recommendations.iterrows():
        print(f"  Item {row['item_id']}: Score = {row['score']:.4f}")

def demo_web_interface():
    """Demonstrate web interface instructions"""
    print_header("WEB INTERFACE DEMO")
    
    print("🌐 To launch the interactive web interface:")
    print("   streamlit run app.py")
    print("\n📋 The web interface provides:")
    print("   • Data visualization and statistics")
    print("   • Interactive model training")
    print("   • Real-time recommendation generation")
    print("   • Model performance comparison")
    print("   • User and item analysis")
    
    print("\n🚀 Features available in the web interface:")
    print("   • Multiple NCF architectures (GMF, MLP, NeuMF)")
    print("   • Configurable hyperparameters")
    print("   • Interactive visualizations")
    print("   • Real-time model training")
    print("   • Personalized recommendations")

def main():
    """Main demo function"""
    print("🧠 Neural Collaborative Filtering Demo")
    print("======================================")
    
    try:
        # Demo 1: Data Generation
        df = demo_data_generation()
        
        # Demo 2: Model Comparison
        results_df = demo_model_comparison(df)
        
        # Demo 3: Recommendations
        demo_recommendations(df, results_df)
        
        # Demo 4: Web Interface
        demo_web_interface()
        
        print_header("DEMO COMPLETED")
        print("✅ All demonstrations completed successfully!")
        print("\n📚 Next steps:")
        print("   • Run 'streamlit run app.py' for the web interface")
        print("   • Modify Config parameters for experimentation")
        print("   • Integrate your own data using MockDatabase as template")
        print("   • Extend models by inheriting from BaseNCF")
        
    except Exception as e:
        print(f"❌ Demo failed with error: {e}")
        print("Please check your installation and try again.")

if __name__ == "__main__":
    main()
