"""
Project 139: Neural Collaborative Filtering (NCF)
================================================

A modern implementation of Neural Collaborative Filtering using PyTorch.
This project demonstrates advanced recommendation system techniques including:
- Generalized Matrix Factorization (GMF)
- Multi-Layer Perceptron (MLP) 
- Neural Matrix Factorization (NeuMF)
- Modern evaluation metrics and techniques

Author: AI Assistant
Date: 2024
"""

import json
import logging
from pathlib import Path

# Import our NCF models
from ncf_models import (
    Config, MockDatabase, GMF, MLP, NeuMF, 
    NCFTrainer, create_data_loaders
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Main function to run the NCF experiment"""
    logger.info("Starting Neural Collaborative Filtering experiment")
    
    # Configuration
    config = Config()
    
    # Generate mock data
    logger.info("Generating mock database...")
    db = MockDatabase(num_users=1000, num_items=500)
    df = db.get_data()
    
    logger.info(f"Generated {len(df)} interactions between {df['user_id'].nunique()} users and {df['item_id'].nunique()} items")
    
    # Get unique counts
    num_users = df['user_id'].nunique()
    num_items = df['item_id'].nunique()
    
    # Create data loaders
    train_loader, test_loader = create_data_loaders(df, config)
    
    # Test different models
    models = {
        'GMF': GMF(num_users, num_items, config),
        'MLP': MLP(num_users, num_items, config),
        'NeuMF': NeuMF(num_users, num_items, config)
    }
    
    results = {}
    
    for model_name, model in models.items():
        logger.info(f"\nTraining {model_name} model...")
        
        # Create trainer
        trainer = NCFTrainer(model, config)
        
        # Training loop
        for epoch in range(config.epochs):
            train_loss = trainer.train_epoch(train_loader)
            if epoch % 5 == 0:
                logger.info(f"Epoch {epoch+1}/{config.epochs} - Loss: {train_loss:.4f}")
        
        # Evaluation
        metrics = trainer.evaluate(test_loader)
        results[model_name] = metrics
        
        logger.info(f"{model_name} Results:")
        for metric, value in metrics.items():
            logger.info(f"  {metric}: {value:.4f}")
    
    # Save results (convert numpy types to Python types for JSON serialization)
    serializable_results = {}
    for model_name, metrics in results.items():
        serializable_results[model_name] = {
            metric: float(value) for metric, value in metrics.items()
        }
    
    with open('results.json', 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    logger.info("\nExperiment completed! Results saved to results.json")

if __name__ == "__main__":
    main()