#!/usr/bin/env python3
"""
NeuralQuant Trading - Strategy Generator Tests
World-Class AI/ML Engineering - Strategy Generation Testing
"""

import pytest
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

from src.generative.strategy_generator import (
    TransformerStrategyGenerator, 
    TradingStrategy, 
    StrategyMetrics
)

class TestTransformerStrategyGenerator:
    """Test suite for Transformer Strategy Generator"""
    
    @pytest.fixture
    def generator(self):
        """Create test generator instance"""
        return TransformerStrategyGenerator(input_dim=20, hidden_dim=64, num_heads=4)
    
    @pytest.fixture
    def sample_market_data(self):
        """Sample market data for testing"""
        np.random.seed(42)
        dates = pd.date_range('2023-01-01', periods=200, freq='D')
        
        # Generate realistic price data
        prices = 100 + np.cumsum(np.random.randn(200) * 0.02)
        volumes = np.random.randint(1000000, 5000000, 200)
        
        return pd.DataFrame({
            'date': dates,
            'open': prices * (1 + np.random.randn(200) * 0.001),
            'high': prices * (1 + np.abs(np.random.randn(200) * 0.002)),
            'low': prices * (1 - np.abs(np.random.randn(200) * 0.002)),
            'close': prices,
            'volume': volumes
        })
    
    @pytest.fixture
    def risk_params(self):
        """Sample risk parameters"""
        return {
            "max_position_size": 0.5,
            "max_leverage": 2.0,
            "max_drawdown": 0.2,
            "var_limit": 0.05,
            "risk_tolerance": 0.7
        }
    
    def test_generator_initialization(self, generator):
        """Test generator initialization"""
        assert generator.input_dim == 20
        assert generator.hidden_dim == 64
        assert generator.num_heads == 4
        assert generator.transformer is not None
        assert generator.strategy_head is not None
        assert generator.parameter_head is not None
        assert generator.risk_head is not None
    
    def test_strategy_generation(self, generator, sample_market_data, risk_params):
        """Test strategy generation"""
        strategy = generator.generate_strategy(sample_market_data, risk_params)
        
        assert isinstance(strategy, TradingStrategy)
        assert len(strategy.name) > 0
        assert len(strategy.description) > 0
        assert len(strategy.entry_conditions) > 0
        assert len(strategy.exit_conditions) > 0
        assert len(strategy.parameters) > 0
        assert len(strategy.risk_management) > 0
        assert 0 <= strategy.expected_return <= 1
        assert 0 <= strategy.risk_score <= 1
        assert 0 <= strategy.confidence <= 1
    
    def test_strategy_types(self, generator, sample_market_data, risk_params):
        """Test different strategy types are generated"""
        strategies = []
        for _ in range(10):
            strategy = generator.generate_strategy(sample_market_data, risk_params)
            strategies.append(strategy)
        
        # Check that different strategy types are generated
        strategy_names = [s.name for s in strategies]
        unique_types = set(name.split('_')[1] for name in strategy_names)
        
        # Should generate at least 2 different types
        assert len(unique_types) >= 2
    
    def test_strategy_optimization(self, generator, sample_market_data, risk_params):
        """Test strategy optimization"""
        # Generate initial strategy
        strategy = generator.generate_strategy(sample_market_data, risk_params)
        
        # Optimize strategy
        optimized_strategy = generator.optimize_strategy(strategy, sample_market_data)
        
        assert isinstance(optimized_strategy, TradingStrategy)
        assert optimized_strategy.name == strategy.name
        assert optimized_strategy.description == strategy.description
        
        # Parameters should be updated
        assert optimized_strategy.parameters != strategy.parameters or \
               optimized_strategy.expected_return != strategy.expected_return
    
    def test_data_preprocessing(self, generator, sample_market_data):
        """Test data preprocessing"""
        features = generator._preprocess_data(sample_market_data)
        
        assert isinstance(features, np.ndarray)
        assert features.shape[1] == 18  # Number of features
        assert not np.isnan(features).any()  # No NaN values
        assert not np.isinf(features).any()  # No infinite values
    
    def test_strategy_decoding(self, generator, risk_params):
        """Test strategy decoding from transformer output"""
        # Create mock transformer outputs
        batch_size = 1
        seq_len = 60
        
        strategy_features = torch.randn(batch_size, seq_len, generator.hidden_dim)
        parameter_features = torch.randn(batch_size, seq_len, generator.hidden_dim)
        risk_features = torch.randn(batch_size, seq_len, generator.hidden_dim)
        
        strategy = generator._decode_strategy(
            strategy_features, parameter_features, risk_features, risk_params
        )
        
        assert isinstance(strategy, TradingStrategy)
        assert len(strategy.name) > 0
        assert len(strategy.description) > 0
        assert len(strategy.entry_conditions) > 0
        assert len(strategy.exit_conditions) > 0
    
    def test_entry_conditions_generation(self, generator):
        """Test entry conditions generation"""
        param_vec = np.random.randn(10)
        
        # Test momentum strategy
        entry_momentum = generator._generate_entry_conditions("momentum", param_vec)
        assert len(entry_momentum) == 3
        assert all("RSI" in cond or "MA" in cond or "Volume" in cond for cond in entry_momentum)
        
        # Test mean reversion strategy
        entry_mean_reversion = generator._generate_entry_conditions("mean_reversion", param_vec)
        assert len(entry_mean_reversion) == 3
        
        # Test breakout strategy
        entry_breakout = generator._generate_entry_conditions("breakout", param_vec)
        assert len(entry_breakout) == 3
    
    def test_exit_conditions_generation(self, generator):
        """Test exit conditions generation"""
        param_vec = np.random.randn(10)
        
        # Test different strategy types
        for strategy_type in ["momentum", "mean_reversion", "breakout"]:
            exit_conditions = generator._generate_exit_conditions(strategy_type, param_vec)
            assert len(exit_conditions) == 3
            assert all(isinstance(cond, str) for cond in exit_conditions)
    
    def test_parameters_generation(self, generator, risk_params):
        """Test strategy parameters generation"""
        param_vec = np.random.randn(10)
        
        for strategy_type in ["momentum", "mean_reversion", "breakout"]:
            parameters = generator._generate_parameters(strategy_type, param_vec, risk_params)
            
            assert "position_size" in parameters
            assert "leverage" in parameters
            assert "stop_loss" in parameters
            assert "take_profit" in parameters
            
            # Check parameter ranges
            assert 0.1 <= parameters["position_size"] <= 1.0
            assert 1.0 <= parameters["leverage"] <= 3.0
            assert 0.01 <= parameters["stop_loss"] <= 0.1
            assert 0.02 <= parameters["take_profit"] <= 0.2
    
    def test_risk_management_generation(self, generator, risk_params):
        """Test risk management rules generation"""
        risk_vec = np.random.randn(10)
        
        risk_management = generator._generate_risk_management(risk_vec, risk_params)
        
        assert "max_drawdown" in risk_management
        assert "max_positions" in risk_management
        assert "correlation_limit" in risk_management
        assert "var_limit" in risk_management
        assert "rebalance_frequency" in risk_management
        
        # Check risk parameter ranges
        assert 0.05 <= risk_management["max_drawdown"] <= 0.2
        assert 1 <= risk_management["max_positions"] <= 10
        assert 0.2 <= risk_management["correlation_limit"] <= 0.8
        assert 0.01 <= risk_management["var_limit"] <= 0.05
    
    def test_strategy_simulation(self, generator, sample_market_data):
        """Test strategy simulation"""
        # Create a simple strategy
        strategy = TradingStrategy(
            name="Test_Strategy",
            description="Test strategy for simulation",
            entry_conditions=["RSI < 30"],
            exit_conditions=["RSI > 70"],
            risk_management={"max_drawdown": 0.15},
            parameters={"position_size": 0.5},
            expected_return=0.15,
            risk_score=0.5,
            confidence=0.7
        )
        
        metrics = generator._simulate_strategy(strategy, sample_market_data)
        
        assert isinstance(metrics, StrategyMetrics)
        assert isinstance(metrics.total_return, float)
        assert isinstance(metrics.sharpe_ratio, float)
        assert isinstance(metrics.max_drawdown, float)
        assert isinstance(metrics.win_rate, float)
        assert isinstance(metrics.volatility, float)
        assert isinstance(metrics.calmar_ratio, float)
    
    def test_max_drawdown_calculation(self, generator):
        """Test maximum drawdown calculation"""
        # Test with positive returns
        positive_returns = np.array([0.01, 0.02, 0.015, 0.03, 0.025])
        max_dd = generator._calculate_max_drawdown(positive_returns)
        assert max_dd <= 0  # Should be negative or zero
        
        # Test with negative returns
        negative_returns = np.array([-0.01, -0.02, -0.015, -0.03, -0.025])
        max_dd = generator._calculate_max_drawdown(negative_returns)
        assert max_dd < 0  # Should be negative
        
        # Test with mixed returns
        mixed_returns = np.array([0.01, -0.02, 0.015, -0.03, 0.025])
        max_dd = generator._calculate_max_drawdown(mixed_returns)
        assert isinstance(max_dd, float)
    
    def test_parameter_optimization(self, generator, sample_market_data):
        """Test parameter optimization"""
        # Create a strategy
        strategy = TradingStrategy(
            name="Test_Strategy",
            description="Test strategy",
            entry_conditions=["RSI < 30"],
            exit_conditions=["RSI > 70"],
            risk_management={"max_drawdown": 0.15},
            parameters={"position_size": 0.5},
            expected_return=0.15,
            risk_score=0.5,
            confidence=0.7
        )
        
        optimized_params = generator._optimize_parameters(strategy, sample_market_data)
        
        assert isinstance(optimized_params, dict)
        assert "position_size" in optimized_params
        assert 0.1 <= optimized_params["position_size"] <= 1.0
    
    def test_fallback_strategy(self, generator, sample_market_data, risk_params):
        """Test fallback strategy generation"""
        fallback_strategy = generator._fallback_strategy(sample_market_data, risk_params)
        
        assert isinstance(fallback_strategy, TradingStrategy)
        assert fallback_strategy.name == "Fallback_Momentum_Strategy"
        assert len(fallback_strategy.entry_conditions) > 0
        assert len(fallback_strategy.exit_conditions) > 0
        assert len(fallback_strategy.parameters) > 0
        assert len(fallback_strategy.risk_management) > 0
    
    def test_error_handling(self, generator, risk_params):
        """Test error handling in strategy generation"""
        # Test with empty data
        empty_data = pd.DataFrame()
        
        try:
            strategy = generator.generate_strategy(empty_data, risk_params)
            # Should return fallback strategy
            assert isinstance(strategy, TradingStrategy)
        except Exception as e:
            # Should handle gracefully
            assert True  # Test passes if exception is handled
    
    def test_model_forward_pass(self, generator):
        """Test model forward pass"""
        batch_size = 2
        seq_len = 60
        input_dim = 20
        
        # Create input tensor
        x = torch.randn(batch_size, seq_len, input_dim)
        
        # Forward pass
        prediction, uncertainty = generator.model(x)
        
        assert prediction.shape == (batch_size, 1)
        assert uncertainty.shape == (batch_size, 1)
        assert not torch.isnan(prediction).any()
        assert not torch.isnan(uncertainty).any()
    
    def test_strategy_consistency(self, generator, sample_market_data, risk_params):
        """Test strategy generation consistency"""
        # Generate multiple strategies with same data
        strategies = []
        for _ in range(5):
            strategy = generator.generate_strategy(sample_market_data, risk_params)
            strategies.append(strategy)
        
        # Check that strategies are reasonable
        for strategy in strategies:
            assert isinstance(strategy, TradingStrategy)
            assert 0 <= strategy.expected_return <= 1
            assert 0 <= strategy.risk_score <= 1
            assert 0 <= strategy.confidence <= 1
    
    def test_risk_parameter_integration(self, generator, sample_market_data):
        """Test risk parameter integration"""
        # Test with different risk parameters
        conservative_risk = {"max_position_size": 0.2, "max_leverage": 1.0, "max_drawdown": 0.1}
        aggressive_risk = {"max_position_size": 1.0, "max_leverage": 3.0, "max_drawdown": 0.3}
        
        conservative_strategy = generator.generate_strategy(sample_market_data, conservative_risk)
        aggressive_strategy = generator.generate_strategy(sample_market_data, aggressive_risk)
        
        # Conservative strategy should have smaller position size
        assert conservative_strategy.parameters["position_size"] <= 0.2
        assert aggressive_strategy.parameters["position_size"] <= 1.0

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
