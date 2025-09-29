"""
Test suite for Neural Collaborative Filtering project
"""

import pytest
import torch
import pandas as pd
import numpy as np
from ncf_models import (
    Config, MockDatabase, GMF, MLP, NeuMF, 
    NCFTrainer, create_data_loaders
)

def test_config():
    """Test Config dataclass"""
    config = Config()
    assert config.embedding_dim == 64
    assert config.learning_rate == 0.001
    assert config.mlp_layers == [128, 64, 32]

def test_mock_database():
    """Test MockDatabase generation"""
    db = MockDatabase(num_users=10, num_items=5)
    df = db.get_data()
    
    assert len(df) > 0
    assert 'user_id' in df.columns
    assert 'item_id' in df.columns
    assert 'rating' in df.columns
    assert df['user_id'].nunique() <= 10
    assert df['item_id'].nunique() <= 5

def test_gmf_model():
    """Test GMF model"""
    config = Config(embedding_dim=16)
    model = GMF(num_users=10, num_items=5, config=config)
    
    user_ids = torch.tensor([0, 1, 2])
    item_ids = torch.tensor([0, 1, 2])
    
    output = model(user_ids, item_ids)
    assert output.shape == (3, 1)
    assert torch.all(output >= 0) and torch.all(output <= 1)

def test_mlp_model():
    """Test MLP model"""
    config = Config(embedding_dim=16)
    model = MLP(num_users=10, num_items=5, config=config)
    
    user_ids = torch.tensor([0, 1, 2])
    item_ids = torch.tensor([0, 1, 2])
    
    output = model(user_ids, item_ids)
    assert output.shape == (3, 1)
    assert torch.all(output >= 0) and torch.all(output <= 1)

def test_neumf_model():
    """Test NeuMF model"""
    config = Config(embedding_dim=16)
    model = NeuMF(num_users=10, num_items=5, config=config)
    
    user_ids = torch.tensor([0, 1, 2])
    item_ids = torch.tensor([0, 1, 2])
    
    output = model(user_ids, item_ids)
    assert output.shape == (3, 1)
    assert torch.all(output >= 0) and torch.all(output <= 1)

def test_data_loaders():
    """Test data loader creation"""
    # Create small test data
    data = {
        'user_id': [0, 0, 1, 1, 2, 2],
        'item_id': [0, 1, 1, 2, 0, 2],
        'rating': [4, 5, 3, 4, 5, 3]
    }
    df = pd.DataFrame(data)
    
    config = Config(batch_size=2)
    train_loader, test_loader = create_data_loaders(df, config)
    
    # Check that loaders are created
    assert train_loader is not None
    assert test_loader is not None
    
    # Check batch structure
    for batch in train_loader:
        user_ids, item_ids, labels = batch
        assert user_ids.shape[0] <= config.batch_size
        assert item_ids.shape[0] <= config.batch_size
        assert labels.shape[0] <= config.batch_size
        break

def test_trainer():
    """Test NCFTrainer"""
    config = Config(embedding_dim=16, epochs=1)
    model = GMF(num_users=10, num_items=5, config=config)
    trainer = NCFTrainer(model, config)
    
    # Create dummy data
    data = {
        'user_id': [0, 0, 1, 1, 2, 2],
        'item_id': [0, 1, 1, 2, 0, 2],
        'rating': [4, 5, 3, 4, 5, 3]
    }
    df = pd.DataFrame(data)
    
    train_loader, test_loader = create_data_loaders(df, config)
    
    # Test training
    loss = trainer.train_epoch(train_loader)
    assert isinstance(loss, float)
    assert loss >= 0
    
    # Test evaluation
    metrics = trainer.evaluate(test_loader)
    assert 'mse' in metrics
    assert 'mae' in metrics
    assert 'accuracy' in metrics
    assert all(isinstance(v, float) for v in metrics.values())

if __name__ == "__main__":
    pytest.main([__file__])
