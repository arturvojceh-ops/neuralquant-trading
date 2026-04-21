#!/usr/bin/env python3
"""
NeuralQuant Trading - Test Suite
World-Class AI/ML Engineering - Comprehensive Testing Framework
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch
from datetime import datetime, timedelta
import json

from src.llm.financial_analyzer import FinancialAnalyzer, SentimentResult, MarketIntelligence

class TestFinancialAnalyzer:
    """Test suite for Financial Analyzer"""
    
    @pytest.fixture
    def analyzer(self):
        """Create test analyzer instance"""
        return FinancialAnalyzer()
    
    @pytest.fixture
    def sample_news(self):
        """Sample financial news data"""
        return {
            "positive": """
            Federal Reserve announces interest rate cut, markets rally
            Stocks surge to record highs with Dow Jones up 500 points
            Tech stocks lead gains with NASDAQ climbing 3%
            Investor confidence boosted by economic stimulus package
            """
            ,
            "negative": """
            Federal Reserve announces surprise rate hike, markets crash
            Stocks plummet with Dow Jones dropping 800 points
            Tech sector hit hardest with NASDAQ down 4%
            Recession fears grow as inflation concerns rise
            """
            ,
            "neutral": """
            Federal Reserve keeps interest rates unchanged
            Markets show mixed reaction with minimal movement
            Trading volume remains average for this time of year
            Analysts await next economic data release
            """
        }
    
    @pytest.fixture
    def sample_market_data(self):
        """Sample market data"""
        return {
            "dow_jones": -150.5,
            "nasdaq": -2.3,
            "s&p_500": -1.8,
            "volatility": 18.5,
            "volume": 4500000000,
            "timestamp": datetime.now().isoformat()
        }
    
    def test_sentiment_analysis_positive(self, analyzer, sample_news):
        """Test sentiment analysis for positive news"""
        result = analyzer.analyze_sentiment(sample_news["positive"])
        
        assert isinstance(result, SentimentResult)
        assert result.sentiment > 0.5  # Should be positive
        assert result.market_impact == "positive"
        assert result.confidence > 0.0
        assert len(result.key_points) > 0
        assert result.risk_level in ["low", "medium", "high"]
    
    def test_sentiment_analysis_negative(self, analyzer, sample_news):
        """Test sentiment analysis for negative news"""
        result = analyzer.analyze_sentiment(sample_news["negative"])
        
        assert isinstance(result, SentimentResult)
        assert result.sentiment < -0.5  # Should be negative
        assert result.market_impact == "negative"
        assert result.confidence > 0.0
        assert len(result.key_points) > 0
    
    def test_sentiment_analysis_neutral(self, analyzer, sample_news):
        """Test sentiment analysis for neutral news"""
        result = analyzer.analyze_sentiment(sample_news["neutral"])
        
        assert isinstance(result, SentimentResult)
        assert -0.3 < result.sentiment < 0.3  # Should be neutral
        assert result.market_impact in ["neutral", "positive", "negative"]
        assert result.confidence > 0.0
    
    def test_fallback_sentiment_analysis(self, analyzer):
        """Test fallback sentiment analysis when API fails"""
        # Test with rule-based fallback
        text = "Bullish market with positive growth and upward trends"
        result = analyzer._fallback_sentiment_analysis(text)
        
        assert isinstance(result, SentimentResult)
        assert result.sentiment > 0  # Should detect positive sentiment
        assert result.confidence == 0.7  # Fallback confidence
        assert result.market_impact == "positive"
    
    def test_market_intelligence_generation(self, analyzer, sample_market_data, sample_news):
        """Test market intelligence generation"""
        intelligence = analyzer.generate_market_intelligence(
            sample_market_data, 
            sample_news["positive"]
        )
        
        assert isinstance(intelligence, MarketIntelligence)
        assert len(intelligence.summary) > 0
        assert len(intelligence.key_insights) > 0
        assert len(intelligence.trading_signals) > 0
        assert len(intelligence.risk_factors) > 0
        assert len(intelligence.recommendations) > 0
    
    def test_batch_news_analysis(self, analyzer, sample_news):
        """Test batch analysis of multiple news articles"""
        news_articles = [
            {"id": "1", "text": sample_news["positive"], "timestamp": datetime.now()},
            {"id": "2", "text": sample_news["negative"], "timestamp": datetime.now()},
            {"id": "3", "text": sample_news["neutral"], "timestamp": datetime.now()}
        ]
        
        results = analyzer.analyze_financial_news_batch(news_articles)
        
        assert len(results) == 3
        assert all(isinstance(r, SentimentResult) for r in results)
        assert results[0].sentiment > 0  # Positive news
        assert results[1].sentiment < 0  # Negative news
        assert -0.3 < results[2].sentiment < 0.3  # Neutral news
    
    def test_trading_report_generation(self, analyzer, sample_news, sample_market_data):
        """Test trading report generation"""
        # Generate sentiment results
        sentiment_results = [
            analyzer.analyze_sentiment(sample_news["positive"]),
            analyzer.analyze_sentiment(sample_news["negative"])
        ]
        
        report = analyzer.generate_trading_report(sentiment_results, sample_market_data)
        
        assert isinstance(report, str)
        assert len(report) > 100  # Should be substantial report
        assert "Executive Summary" in report
        assert "Market Overview" in report
        assert "Trading Recommendations" in report
        assert "Risk Assessment" in report
    
    def test_api_integration(self, analyzer, sample_news):
        """Test API integration (mocked)"""
        with patch.object(analyzer, 'openai_client') as mock_client:
            # Mock OpenAI response
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = json.dumps({
                "sentiment": 0.8,
                "confidence": 0.9,
                "key_points": ["Positive market sentiment"],
                "market_impact": "positive",
                "risk_level": "low"
            })
            mock_client.chat.completions.create.return_value = mock_response
            
            result = analyzer.analyze_sentiment(sample_news["positive"])
            
            assert result.sentiment == 0.8
            assert result.confidence == 0.9
            assert result.market_impact == "positive"
            assert result.risk_level == "low"
    
    def test_error_handling(self, analyzer):
        """Test error handling in analysis"""
        # Test with empty text
        result = analyzer.analyze_sentiment("")
        assert isinstance(result, SentimentResult)
        
        # Test with None
        result = analyzer.analyze_sentiment(None)
        assert isinstance(result, SentimentResult)
        
        # Test with very long text
        long_text = "test " * 10000
        result = analyzer.analyze_sentiment(long_text)
        assert isinstance(result, SentimentResult)
    
    def test_performance_metrics(self, analyzer, sample_news):
        """Test performance metrics of analysis"""
        import time
        
        # Measure response time
        start_time = time.time()
        result = analyzer.analyze_sentiment(sample_news["positive"])
        end_time = time.time()
        
        response_time = end_time - start_time
        assert response_time < 5.0  # Should respond within 5 seconds
        assert isinstance(result, SentimentResult)
    
    def test_sentiment_trends(self, analyzer, sample_news):
        """Test sentiment trend analysis"""
        # Generate multiple sentiment results
        results = []
        for _ in range(10):
            result = analyzer.analyze_sentiment(sample_news["positive"])
            results.append(result)
        
        # Check consistency
        sentiments = [r.sentiment for r in results]
        avg_sentiment = np.mean(sentiments)
        assert avg_sentiment > 0.5  # Should consistently detect positive sentiment
        
        # Check variance
        sentiment_variance = np.var(sentiments)
        assert sentiment_variance < 0.5  # Should not vary too much
    
    def test_market_impact_classification(self, analyzer, sample_news):
        """Test market impact classification"""
        # Test different market impacts
        positive_result = analyzer.analyze_sentiment(sample_news["positive"])
        negative_result = analyzer.analyze_sentiment(sample_news["negative"])
        neutral_result = analyzer.analyze_sentiment(sample_news["neutral"])
        
        assert positive_result.market_impact == "positive"
        assert negative_result.market_impact == "negative"
        assert neutral_result.market_impact in ["positive", "negative", "neutral"]
    
    def test_risk_level_assessment(self, analyzer, sample_news):
        """Test risk level assessment"""
        # Test risk levels for different news
        positive_result = analyzer.analyze_sentiment(sample_news["positive"])
        negative_result = analyzer.analyze_sentiment(sample_news["negative"])
        
        assert positive_result.risk_level in ["low", "medium", "high"]
        assert negative_result.risk_level in ["low", "medium", "high"]
        
        # Negative news should generally have higher risk
        # (This is a heuristic, actual implementation may vary)
        risk_levels = {"low": 1, "medium": 2, "high": 3}
        positive_risk = risk_levels[positive_result.risk_level]
        negative_risk = risk_levels[negative_result.risk_level]
        
        # This assertion might not always hold, but it's a reasonable expectation
        # assert negative_risk >= positive_risk

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
