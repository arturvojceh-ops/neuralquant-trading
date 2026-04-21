#!/usr/bin/env python3
"""
NeuralQuant Trading - Predictive Models
World-Class AI/ML Engineering - SOTA Price Prediction and Risk Assessment
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class PredictionResult:
    """Prediction result with confidence intervals"""
    prediction: float
    confidence: float
    upper_bound: float
    lower_bound: float
    features_importance: Dict[str, float]
    model_confidence: float
    timestamp: datetime

@dataclass
class RiskAssessment:
    """Risk assessment result"""
    volatility: float
    var_95: float  # Value at Risk 95%
    expected_shortfall: float
    max_drawdown_risk: float
    correlation_risk: float
    liquidity_risk: float

class LSTMPricePredictor(nn.Module):
    """LSTM-based price prediction model"""
    
    def __init__(self, input_dim: int = 20, hidden_dim: int = 128, 
                 num_layers: int = 3, dropout: float = 0.2):
        """
        Initialize LSTM Price Predictor
        
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(LSTMPricePredictor, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            dropout=dropout,
            batch_first=True
        )
        
        # Output layers
        self.fc1 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc2 = nn.Linear(hidden_dim // 2, hidden_dim // 4)
        self.fc3 = nn.Linear(hidden_dim // 4, 1)
        
        # Uncertainty estimation
        self.uncertainty_fc = nn.Linear(hidden_dim, 1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Activation
        self.relu = nn.ReLU()
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                param.data.fill_(0)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_dim)
            
        Returns:
            Prediction and uncertainty
        """
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Attention mechanism
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Global average pooling
        pooled = torch.mean(attn_out, dim=1)
        
        # Fully connected layers
        out = self.dropout(self.relu(self.fc1(pooled)))
        out = self.dropout(self.relu(self.fc2(out)))
        prediction = self.fc3(out)
        
        # Uncertainty estimation
        uncertainty = torch.sigmoid(self.uncertainty_fc(pooled))
        
        return prediction, uncertainty, attn_weights

class TransformerPricePredictor(nn.Module):
    """Transformer-based price prediction model"""
    
    def __init__(self, input_dim: int = 20, d_model: int = 256, 
                 nhead: int = 8, num_layers: int = 6, dropout: float = 0.1):
        """
        Initialize Transformer Price Predictor
        
        Args:
            input_dim: Number of input features
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dropout: Dropout rate
        """
        super(TransformerPricePredictor, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.positional_encoding = self._create_positional_encoding(1000, d_model)
        
        # Transformer encoder
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation='relu',
                batch_first=True
            ),
            num_layers=num_layers
        )
        
        # Output layers
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, d_model // 4)
        self.fc3 = nn.Linear(d_model // 4, 1)
        
        # Uncertainty estimation
        self.uncertainty_fc = nn.Linear(d_model, 1)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Activation
        self.relu = nn.ReLU()
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_positional_encoding(self, max_len: int, d_model: int):
        """Create positional encoding"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-np.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        return pe.unsqueeze(0)
    
    def _initialize_weights(self):
        """Initialize model weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x):
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, sequence_length, input_dim)
            
        Returns:
            Prediction and uncertainty
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_projection(x)
        
        # Add positional encoding
        pos_encoding = self.positional_encoding[:, :seq_len, :].to(x.device)
        x = x + pos_encoding
        
        # Transformer forward pass
        transformer_out = self.transformer(x)
        
        # Global pooling
        pooled = transformer_out.transpose(1, 2)
        pooled = self.global_pool(pooled).squeeze(-1)
        
        # Fully connected layers
        out = self.dropout(self.relu(self.fc1(pooled)))
        out = self.dropout(self.relu(self.fc2(out)))
        prediction = self.fc3(out)
        
        # Uncertainty estimation
        uncertainty = torch.sigmoid(self.uncertainty_fc(pooled))
        
        return prediction, uncertainty

class PricePredictor:
    """World-class price prediction system"""
    
    def __init__(self, model_type: str = "lstm", sequence_length: int = 60):
        """
        Initialize Price Predictor
        
        Args:
            model_type: Type of model ('lstm' or 'transformer')
            sequence_length: Length of input sequence
        """
        self.model_type = model_type
        self.sequence_length = sequence_length
        self.scaler = StandardScaler()
        self.feature_columns = []
        
        # Initialize model
        if model_type == "lstm":
            self.model = LSTMPricePredictor()
        elif model_type == "transformer":
            self.model = TransformerPricePredictor()
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Training history
        self.training_history = []
        self.validation_history = []
        
    def prepare_data(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare data for training/prediction
        
        Args:
            data: Market data with OHLCV
            
        Returns:
            Prepared features and targets
        """
        # Calculate technical indicators
        df = data.copy()
        
        # Returns
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        
        # Moving averages
        df['ma_5'] = df['close'].rolling(5).mean()
        df['ma_10'] = df['close'].rolling(10).mean()
        df['ma_20'] = df['close'].rolling(20).mean()
        df['ma_50'] = df['close'].rolling(50).mean()
        
        # Volatility
        df['volatility_5'] = df['returns'].rolling(5).std()
        df['volatility_20'] = df['returns'].rolling(20).std()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        df['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['close'].ewm(span=12).mean()
        exp2 = df['close'].ewm(span=26).mean()
        df['macd'] = exp1 - exp2
        df['macd_signal'] = df['macd'].ewm(span=9).mean()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_middle'] + (df['bb_std'] * 2)
        df['bb_lower'] = df['bb_middle'] - (df['bb_std'] * 2)
        df['bb_position'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
        
        # Stochastic Oscillator
        df['stoch_k'] = ((df['close'] - df['close'].rolling(14).min()) / 
                        (df['close'].rolling(14).max() - df['close'].rolling(14).min())) * 100
        df['stoch_d'] = df['stoch_k'].rolling(3).mean()
        
        # Volume indicators
        df['volume_ma'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_ma']
        df['vwap'] = (df['close'] * df['volume']).rolling(20).sum() / df['volume'].rolling(20).sum()
        
        # Price position
        df['price_position'] = (df['close'] - df['close'].rolling(50).min()) / \
                              (df['close'].rolling(50).max() - df['close'].rolling(50).min())
        
        # Select features
        feature_columns = [
            'returns', 'log_returns', 'ma_5', 'ma_10', 'ma_20', 'ma_50',
            'volatility_5', 'volatility_20', 'rsi', 'macd', 'macd_signal', 'macd_histogram',
            'bb_position', 'stoch_k', 'stoch_d', 'volume_ratio', 'vwap', 'price_position'
        ]
        
        # Remove NaN values
        df = df[feature_columns + ['close']].dropna()
        
        # Store feature columns
        self.feature_columns = feature_columns
        
        # Prepare features and target
        features = df[feature_columns].values
        target = df['close'].values
        
        # Normalize features
        features = self.scaler.fit_transform(features)
        
        # Create sequences
        X, y = [], []
        for i in range(len(features) - self.sequence_length):
            X.append(features[i:i+self.sequence_length])
            y.append(target[i+self.sequence_length])
        
        return np.array(X), np.array(y)
    
    def train(self, train_data: pd.DataFrame, val_data: pd.DataFrame = None,
              epochs: int = 100, batch_size: int = 32, learning_rate: float = 0.001):
        """
        Train the prediction model
        
        Args:
            train_data: Training data
            val_data: Validation data
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        # Prepare data
        X_train, y_train = self.prepare_data(train_data)
        
        if val_data is not None:
            X_val, y_val = self.prepare_data(val_data)
        else:
            # Split training data for validation
            split_idx = int(len(X_train) * 0.8)
            X_val, y_val = X_train[split_idx:], y_train[split_idx:]
            X_train, y_train = X_train[:split_idx], y_train[:split_idx]
        
        # Convert to tensors
        X_train = torch.FloatTensor(X_train)
        y_train = torch.FloatTensor(y_train).unsqueeze(1)
        X_val = torch.FloatTensor(X_val)
        y_val = torch.FloatTensor(y_val).unsqueeze(1)
        
        # Training setup
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
        
        # Training loop
        self.model.train()
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            # Training
            train_loss = 0.0
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                
                optimizer.zero_grad()
                
                predictions, uncertainties = self.model(batch_X)
                loss = criterion(predictions, batch_y)
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(X_train) / batch_size
            
            # Validation
            self.model.eval()
            with torch.no_grad():
                val_predictions, val_uncertainties = self.model(X_val)
                val_loss = criterion(val_predictions, y_val).item()
            
            # Update learning rate
            scheduler.step(val_loss)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), 'best_model.pth')
            
            # Log progress
            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")
            
            self.training_history.append(train_loss)
            self.validation_history.append(val_loss)
            
            self.model.train()
        
        # Load best model
        self.model.load_state_dict(torch.load('best_model.pth'))
    
    def predict(self, data: pd.DataFrame, horizon: int = 1) -> List[PredictionResult]:
        """
        Make predictions
        
        Args:
            data: Market data
            horizon: Prediction horizon
            
        Returns:
            List of prediction results
        """
        # Prepare data
        X, _ = self.prepare_data(data)
        
        if len(X) == 0:
            raise ValueError("Not enough data for prediction")
        
        # Convert to tensor
        X = torch.FloatTensor(X)
        
        # Make predictions
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for i in range(len(X)):
                sequence = X[i:i+1]
                pred, uncertainty = self.model(sequence)
                
                # Calculate confidence intervals
                std_dev = uncertainty.item() * 0.1  # Scale uncertainty
                upper_bound = pred.item() + 1.96 * std_dev
                lower_bound = pred.item() - 1.96 * std_dev
                
                # Feature importance (simplified)
                feature_importance = {col: 1.0/len(self.feature_columns) 
                                    for col in self.feature_columns}
                
                prediction = PredictionResult(
                    prediction=pred.item(),
                    confidence=1.0 - uncertainty.item(),
                    upper_bound=upper_bound,
                    lower_bound=lower_bound,
                    features_importance=feature_importance,
                    model_confidence=1.0 - uncertainty.item(),
                    timestamp=datetime.now()
                )
                
                predictions.append(prediction)
        
        return predictions
    
    def assess_risk(self, data: pd.DataFrame, predictions: List[PredictionResult]) -> RiskAssessment:
        """
        Assess risk based on predictions
        
        Args:
            data: Historical data
            predictions: Model predictions
            
        Returns:
            Risk assessment
        """
        # Calculate historical volatility
        returns = data['close'].pct_change().dropna()
        volatility = returns.std() * np.sqrt(252)
        
        # Calculate VaR
        var_95 = np.percentile(returns, 5)
        
        # Expected shortfall
        expected_shortfall = returns[returns <= var_95].mean()
        
        # Maximum drawdown risk
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        max_drawdown_risk = np.min(drawdown)
        
        # Correlation risk (simplified)
        correlation_risk = 0.5  # Placeholder
        
        # Liquidity risk (simplified)
        avg_volume = data['volume'].mean()
        current_volume = data['volume'].iloc[-1]
        liquidity_risk = max(0, 1 - current_volume / avg_volume)
        
        return RiskAssessment(
            volatility=volatility,
            var_95=var_95,
            expected_shortfall=expected_shortfall,
            max_drawdown_risk=max_drawdown_risk,
            correlation_risk=correlation_risk,
            liquidity_risk=liquidity_risk
        )
    
    def evaluate_model(self, test_data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate model performance
        
        Args:
            test_data: Test data
            
        Returns:
            Performance metrics
        """
        # Make predictions
        predictions = self.predict(test_data)
        
        # Prepare actual values
        _, y_actual = self.prepare_data(test_data)
        
        # Calculate metrics
        y_pred = [p.prediction for p in predictions]
        
        mse = mean_squared_error(y_actual, y_pred)
        mae = mean_absolute_error(y_actual, y_pred)
        rmse = np.sqrt(mse)
        
        # Direction accuracy
        actual_direction = np.diff(y_actual) > 0
        pred_direction = np.diff(y_pred) > 0
        direction_accuracy = np.mean(actual_direction == pred_direction)
        
        return {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'direction_accuracy': direction_accuracy
        }

# Example usage
if __name__ == "__main__":
    # Generate sample data
    dates = pd.date_range('2023-01-01', periods=500, freq='D')
    np.random.seed(42)
    
    # Simulate price data with trend and volatility
    trend = np.linspace(100, 150, 500)
    noise = np.cumsum(np.random.randn(500) * 0.5)
    prices = trend + noise
    
    # Generate volume data
    volumes = np.random.randint(1000000, 5000000, 500)
    
    # Create DataFrame
    data = pd.DataFrame({
        'date': dates,
        'open': prices * (1 + np.random.randn(500) * 0.001),
        'high': prices * (1 + np.abs(np.random.randn(500) * 0.002)),
        'low': prices * (1 - np.abs(np.random.randn(500) * 0.002)),
        'close': prices,
        'volume': volumes
    })
    
    # Split data
    train_size = int(len(data) * 0.8)
    train_data = data[:train_size]
    test_data = data[train_size:]
    
    # Initialize predictor
    predictor = PricePredictor(model_type="lstm", sequence_length=60)
    
    # Train model
    print("Training model...")
    predictor.train(train_data, epochs=50)
    
    # Make predictions
    print("Making predictions...")
    predictions = predictor.predict(test_data)
    
    # Evaluate model
    metrics = predictor.evaluate_model(test_data)
    print(f"Model Performance: {metrics}")
    
    # Risk assessment
    risk = predictor.assess_risk(test_data, predictions)
    print(f"Risk Assessment: {risk}")
    
    # Show some predictions
    print("\nSample Predictions:")
    for i, pred in enumerate(predictions[:5]):
        print(f"Prediction {i+1}: {pred.prediction:.2f} (±{pred.upper_bound - pred.prediction:.2f})")
        print(f"  Confidence: {pred.confidence:.3f}")
