# Neural Collaborative Filtering (NCF)

A modern implementation of Neural Collaborative Filtering using PyTorch, featuring advanced recommendation system techniques and a beautiful web interface.

## Features

- **Multiple NCF Architectures**: GMF, MLP, and NeuMF implementations
- **Modern PyTorch Practices**: Type hints, dataclasses, and clean architecture
- **Realistic Mock Database**: Generates user-item interactions with realistic patterns
- **Interactive Web UI**: Streamlit-based interface for model training and recommendations
- **Comprehensive Evaluation**: Multiple metrics including MSE, MAE, and accuracy
- **GPU Support**: Automatic CUDA detection and utilization
- **Configurable Parameters**: Easy hyperparameter tuning through configuration classes

## Requirements

- Python 3.8+
- PyTorch 2.0+
- See `requirements.txt` for complete dependencies

## 🛠️ Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd neural-collaborative-filtering
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### Command Line Usage

Run the main experiment:
```bash
python 139.py
```

This will:
- Generate mock data with 1000 users and 500 items
- Train GMF, MLP, and NeuMF models
- Compare performance metrics
- Save results to `results.json`

### Web Interface

Launch the interactive web application:
```bash
streamlit run app.py
```

The web interface provides:
- **Data Overview**: Visualizations of user-item interactions
- **Recommendations**: Generate personalized recommendations for any user
- **Model Training**: Train and compare different NCF architectures
- **Analysis**: Detailed statistics and correlation analysis

## Architecture

### Models Implemented

1. **GMF (Generalized Matrix Factorization)**
   - Element-wise product of user and item embeddings
   - Linear prediction layer
   - Good baseline for collaborative filtering

2. **MLP (Multi-Layer Perceptron)**
   - Concatenated user and item embeddings
   - Deep neural network with dropout
   - Captures non-linear user-item interactions

3. **NeuMF (Neural Matrix Factorization)**
   - Combines GMF and MLP paths
   - Learns both linear and non-linear patterns
   - State-of-the-art performance

### Key Components

- `Config`: Dataclass for hyperparameter management
- `MockDatabase`: Generates realistic interaction data
- `BaseNCF`: Abstract base class for all NCF models
- `NCFTrainer`: Handles training and evaluation
- `create_data_loaders`: Data preprocessing and loader creation

## Data Format

The system expects data in the following format:

| user_id | item_id | rating | timestamp |
|---------|---------|--------|-----------|
| 0       | 1       | 4      | 1640995200|
| 0       | 2       | 5      | 1640995300|
| 1       | 1       | 3      | 1640995400|

- `user_id`: Unique identifier for users
- `item_id`: Unique identifier for items
- `rating`: Rating score (1-5 scale, converted to binary for implicit feedback)
- `timestamp`: Unix timestamp of interaction

## Configuration

Modify the `Config` class to adjust hyperparameters:

```python
@dataclass
class Config:
    embedding_dim: int = 64          # Embedding dimension
    mlp_layers: List[int] = [128, 64, 32]  # MLP layer sizes
    learning_rate: float = 0.001     # Learning rate
    batch_size: int = 256            # Batch size
    epochs: int = 20                 # Training epochs
    dropout_rate: float = 0.2        # Dropout rate
    weight_decay: float = 1e-4       # L2 regularization
```

## Evaluation Metrics

The system evaluates models using:

- **MSE (Mean Squared Error)**: Regression loss
- **MAE (Mean Absolute Error)**: Average absolute difference
- **Accuracy**: Binary classification accuracy (threshold = 0.5)

## Web Interface Features

### Data Overview Tab
- User and item statistics
- Rating distribution visualization
- Popular items analysis
- Interaction patterns

### Recommendations Tab
- User selection dropdown
- Current user interactions display
- Real-time recommendation generation
- Top-K recommendation display

### Model Training Tab
- Sidebar configuration panel
- Model comparison training
- Performance metrics visualization
- Interactive parameter tuning

### Analysis Tab
- User behavior analysis
- Item popularity statistics
- Correlation heatmaps
- Statistical summaries

## 🔧 Advanced Usage

### Custom Data Integration

To use your own data:

1. Replace the `MockDatabase` class with your data loader
2. Ensure data follows the expected format
3. Update user and item ID mappings if necessary

### Model Customization

Extend the `BaseNCF` class to implement custom architectures:

```python
class CustomNCF(BaseNCF):
    def __init__(self, num_users: int, num_items: int, config: Config):
        super().__init__(num_users, num_items, config)
        # Add custom layers here
    
    def forward(self, user_ids: torch.Tensor, item_ids: torch.Tensor) -> torch.Tensor:
        # Implement custom forward pass
        pass
```

### Hyperparameter Tuning

Use the web interface or modify the `Config` class to experiment with:
- Embedding dimensions
- Learning rates
- Network architectures
- Regularization parameters

## References

- [Neural Collaborative Filtering](https://arxiv.org/abs/1708.05031) - Original NCF paper
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Streamlit Documentation](https://docs.streamlit.io/)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Original NCF paper authors
- PyTorch team for the excellent framework
- Streamlit team for the web interface framework
- The open-source community for various libraries used

---

**Note**: This is a demonstration project for educational purposes. For production use, consider additional optimizations, data preprocessing, and evaluation metrics specific to your domain.
# Neural-Collaborative-Filtering
