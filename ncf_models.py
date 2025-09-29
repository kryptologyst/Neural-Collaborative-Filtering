"""
NCF Models Module
================

Contains the Neural Collaborative Filtering model implementations.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
from sklearn.model_selection import train_test_split
import json
import random
from pathlib import Path
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Config:
    """Configuration class for NCF model parameters"""
    embedding_dim: int = 64
    mlp_layers: List[int] = None
    learning_rate: float = 0.001
    batch_size: int = 256
    epochs: int = 20
    negative_samples: int = 4
    dropout_rate: float = 0.2
    weight_decay: float = 1e-4
    
    def __post_init__(self):
        if self.mlp_layers is None:
            self.mlp_layers = [128, 64, 32]

class MockDatabase:
    """Mock database for generating realistic user-item interaction data"""
    
    def __init__(self, num_users: int = 1000, num_items: int = 500):
        self.num_users = num_users
        self.num_items = num_items
        self.interactions = self._generate_interactions()
    
    def _generate_interactions(self) -> pd.DataFrame:
        """Generate realistic user-item interactions with patterns"""
        interactions = []
        
        # Generate interactions with some patterns
        for user_id in range(self.num_users):
            # Each user interacts with 5-50 items
            num_interactions = random.randint(5, 50)
            
            # Some items are more popular (power law distribution)
            if self.num_items > 1:
                # Create power law distribution
                weights = np.power(np.arange(1, self.num_items + 1), -0.8)
                weights = weights / weights.sum()  # Normalize to sum to 1
                
                popular_items = np.random.choice(
                    self.num_items, 
                    size=min(100, self.num_items), 
                    replace=False,
                    p=weights
                )
            else:
                popular_items = np.array([0])
            
            # Select items for this user
            user_items = np.random.choice(
                popular_items, 
                size=min(num_interactions, len(popular_items)), 
                replace=False
            )
            
            for item_id in user_items:
                # Generate rating (1-5 scale, with some bias)
                rating = random.choices(
                    [1, 2, 3, 4, 5], 
                    weights=[0.1, 0.1, 0.2, 0.3, 0.3]
                )[0]
                interactions.append({
                    'user_id': user_id,
                    'item_id': item_id,
                    'rating': rating,
                    'timestamp': random.randint(1000000000, 2000000000)
                })
        
        return pd.DataFrame(interactions)
    
    def get_data(self) -> pd.DataFrame:
        """Return the generated interaction data"""
        return self.interactions.copy()

class BaseNCF(nn.Module, ABC):
    """Base class for Neural Collaborative Filtering models"""
    
    def __init__(self, num_users: int, num_items: int, config: Config):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.config = config
        
        # User and item embeddings
        self.user_embedding = nn.Embedding(num_users, config.embedding_dim)
        self.item_embedding = nn.Embedding(num_items, config.embedding_dim)
        
        # Initialize embeddings
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)
    
    @abstractmethod
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        pass

class GMF(BaseNCF):
    """Generalized Matrix Factorization model"""
    
    def __init__(self, num_users: int, num_items: int, config: Config):
        super().__init__(num_users, num_items, config)
        self.predict_layer = nn.Linear(config.embedding_dim, 1)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_embedding(user_ids)
        item_embed = self.item_embedding(item_ids)
        
        # Element-wise product (GMF)
        gmf_vector = user_embed * item_embed
        output = self.predict_layer(gmf_vector)
        return torch.sigmoid(output)

class MLP(BaseNCF):
    """Multi-Layer Perceptron model"""
    
    def __init__(self, num_users: int, num_items: int, config: Config):
        super().__init__(num_users, num_items, config)
        
        # Build MLP layers
        layers = []
        input_dim = config.embedding_dim * 2
        
        for layer_dim in config.mlp_layers:
            layers.extend([
                nn.Linear(input_dim, layer_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate)
            ])
            input_dim = layer_dim
        
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_embedding(user_ids)
        item_embed = self.item_embedding(item_ids)
        
        # Concatenate embeddings
        mlp_vector = torch.cat([user_embed, item_embed], dim=1)
        output = self.mlp(mlp_vector)
        return torch.sigmoid(output)

class NeuMF(BaseNCF):
    """Neural Matrix Factorization model combining GMF and MLP"""
    
    def __init__(self, num_users: int, num_items: int, config: Config):
        super().__init__(num_users, num_items, config)
        
        # GMF components
        self.gmf_predict = nn.Linear(config.embedding_dim, 1)
        
        # MLP components
        layers = []
        input_dim = config.embedding_dim * 2
        
        for layer_dim in config.mlp_layers:
            layers.extend([
                nn.Linear(input_dim, layer_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout_rate)
            ])
            input_dim = layer_dim
        
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers)
        
        # Final prediction layer
        self.predict_layer = nn.Linear(2, 1)
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_embedding(user_ids)
        item_embed = self.item_embedding(item_ids)
        
        # GMF path
        gmf_vector = user_embed * item_embed
        gmf_output = self.gmf_predict(gmf_vector)
        
        # MLP path
        mlp_vector = torch.cat([user_embed, item_embed], dim=1)
        mlp_output = self.mlp(mlp_vector)
        
        # Combine both paths
        combined = torch.cat([gmf_output, mlp_output], dim=1)
        output = self.predict_layer(combined)
        return torch.sigmoid(output)

class NCFTrainer:
    """Trainer class for NCF models"""
    
    def __init__(self, model: BaseNCF, config: Config):
        self.model = model
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        # Loss and optimizer
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(
            model.parameters(), 
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
    
    def train_epoch(self, train_loader) -> float:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        
        for batch in train_loader:
            user_ids, item_ids, labels = batch
            user_ids = user_ids.to(self.device)
            item_ids = item_ids.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            predictions = self.model(user_ids, item_ids).squeeze()
            loss = self.criterion(predictions, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def evaluate(self, test_loader) -> Dict[str, float]:
        """Evaluate model performance"""
        self.model.eval()
        predictions = []
        labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                user_ids, item_ids, batch_labels = batch
                user_ids = user_ids.to(self.device)
                item_ids = item_ids.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                batch_predictions = self.model(user_ids, item_ids).squeeze()
                predictions.extend(batch_predictions.cpu().numpy())
                labels.extend(batch_labels.cpu().numpy())
        
        predictions = np.array(predictions)
        labels = np.array(labels)
        
        # Calculate metrics
        mse = np.mean((predictions - labels) ** 2)
        mae = np.mean(np.abs(predictions - labels))
        
        # For binary classification metrics (threshold at 0.5)
        binary_preds = (predictions > 0.5).astype(int)
        binary_labels = (labels > 0.5).astype(int)
        accuracy = np.mean(binary_preds == binary_labels)
        
        return {
            'mse': mse,
            'mae': mae,
            'accuracy': accuracy
        }

def create_data_loaders(df: pd.DataFrame, config: Config) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Create training and testing data loaders"""
    
    # Convert ratings to binary (implicit feedback)
    df['rating'] = (df['rating'] >= 3).astype(int)
    
    # Train/test split
    train_data, test_data = train_test_split(df, test_size=0.2, random_state=42)
    
    # Create datasets
    train_dataset = torch.utils.data.TensorDataset(
        torch.tensor(train_data['user_id'].values, dtype=torch.long),
        torch.tensor(train_data['item_id'].values, dtype=torch.long),
        torch.tensor(train_data['rating'].values, dtype=torch.float32)
    )
    
    test_dataset = torch.utils.data.TensorDataset(
        torch.tensor(test_data['user_id'].values, dtype=torch.long),
        torch.tensor(test_data['item_id'].values, dtype=torch.long),
        torch.tensor(test_data['rating'].values, dtype=torch.float32)
    )
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=config.batch_size, shuffle=False
    )
    
    return train_loader, test_loader
