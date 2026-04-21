#!/usr/bin/env python3
"""
NeuralQuant Trading - LLM Financial Analyzer
World-Class AI/ML Engineering - Financial News Analysis and Sentiment Processing
"""

import openai
import anthropic
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import json
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SentimentResult:
    """Sentiment analysis result"""
    sentiment: float  # -1 to 1 (negative to positive)
    confidence: float  # 0 to 1
    key_points: List[str]
    market_impact: str  # positive, negative, neutral
    risk_level: str  # low, medium, high

@dataclass
class MarketIntelligence:
    """Market intelligence from LLM analysis"""
    summary: str
    key_insights: List[str]
    trading_signals: List[str]
    risk_factors: List[str]
    recommendations: List[str]

class FinancialAnalyzer:
    """World-class LLM-powered financial analysis system"""
    
    def __init__(self, openai_api_key: str = None, anthropic_api_key: str = None):
        """
        Initialize Financial Analyzer with multiple LLM providers
        
        Args:
            openai_api_key: OpenAI API key
            anthropic_api_key: Anthropic API key
        """
        self.openai_client = openai.OpenAI(api_key=openai_api_key) if openai_api_key else None
        self.anthropic_client = anthropic.Anthropic(api_key=anthropic_api_key) if anthropic_api_key else None
        
        # Financial analysis prompts
        self.sentiment_prompt = """
        Analyze the following financial news text and provide:
        1. Sentiment score (-1 to 1, where -1 is very negative, 0 is neutral, 1 is very positive)
        2. Confidence level (0 to 1)
        3. Key points (max 5 bullet points)
        4. Market impact (positive, negative, neutral)
        5. Risk level (low, medium, high)

        Text: {text}
        
        Respond in JSON format:
        {{
            "sentiment": float,
            "confidence": float,
            "key_points": ["point1", "point2", ...],
            "market_impact": "positive|negative|neutral",
            "risk_level": "low|medium|high"
        }}
        """
        
        self.intelligence_prompt = """
        Analyze the following financial market data and news to provide comprehensive market intelligence:
        
        Market Data: {market_data}
        News Summary: {news_summary}
        
        Provide:
        1. Executive summary (2-3 sentences)
        2. Key insights (max 5 bullet points)
        3. Trading signals (buy/sell/hold recommendations with reasoning)
        4. Risk factors (max 5 bullet points)
        5. Strategic recommendations (max 5 bullet points)
        
        Respond in JSON format:
        {{
            "summary": "string",
            "key_insights": ["insight1", "insight2", ...],
            "trading_signals": ["signal1", "signal2", ...],
            "risk_factors": ["risk1", "risk2", ...],
            "recommendations": ["rec1", "rec2", ...]
        }}
        """
    
    def analyze_sentiment(self, text: str, model: str = "gpt-4") -> SentimentResult:
        """
        Analyze sentiment of financial text using LLM
        
        Args:
            text: Financial text to analyze
            model: LLM model to use
            
        Returns:
            SentimentResult with analysis
        """
        try:
            if self.openai_client and model.startswith("gpt"):
                response = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a financial sentiment analysis expert."},
                        {"role": "user", "content": self.sentiment_prompt.format(text=text)}
                    ],
                    temperature=0.1,
                    max_tokens=500
                )
                
                result = json.loads(response.choices[0].message.content)
                return SentimentResult(**result)
            
            elif self.anthropic_client and model.startswith("claude"):
                response = self.anthropic_client.messages.create(
                    model=model,
                    max_tokens=500,
                    messages=[
                        {"role": "user", "content": self.sentiment_prompt.format(text=text)}
                    ]
                )
                
                result = json.loads(response.content[0].text)
                return SentimentResult(**result)
            
            else:
                # Fallback to rule-based sentiment analysis
                return self._fallback_sentiment_analysis(text)
                
        except Exception as e:
            logger.error(f"Error in sentiment analysis: {e}")
            return self._fallback_sentiment_analysis(text)
    
    def generate_market_intelligence(self, market_data: Dict, news_summary: str, model: str = "gpt-4") -> MarketIntelligence:
        """
        Generate comprehensive market intelligence using LLM
        
        Args:
            market_data: Market data dictionary
            news_summary: Summary of recent news
            model: LLM model to use
            
        Returns:
            MarketIntelligence with comprehensive analysis
        """
        try:
            if self.openai_client and model.startswith("gpt"):
                response = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a world-class financial analyst and market intelligence expert."},
                        {"role": "user", "content": self.intelligence_prompt.format(
                            market_data=json.dumps(market_data, indent=2),
                            news_summary=news_summary
                        )}
                    ],
                    temperature=0.2,
                    max_tokens=1000
                )
                
                result = json.loads(response.choices[0].message.content)
                return MarketIntelligence(**result)
            
            elif self.anthropic_client and model.startswith("claude"):
                response = self.anthropic_client.messages.create(
                    model=model,
                    max_tokens=1000,
                    messages=[
                        {"role": "user", "content": self.intelligence_prompt.format(
                            market_data=json.dumps(market_data, indent=2),
                            news_summary=news_summary
                        )}
                    ]
                )
                
                result = json.loads(response.content[0].text)
                return MarketIntelligence(**result)
            
            else:
                # Fallback to basic intelligence
                return self._fallback_intelligence_analysis(market_data, news_summary)
                
        except Exception as e:
            logger.error(f"Error in market intelligence generation: {e}")
            return self._fallback_intelligence_analysis(market_data, news_summary)
    
    def analyze_financial_news_batch(self, news_articles: List[Dict], model: str = "gpt-4") -> List[SentimentResult]:
        """
        Analyze sentiment of multiple news articles
        
        Args:
            news_articles: List of news article dictionaries
            model: LLM model to use
            
        Returns:
            List of SentimentResult objects
        """
        results = []
        
        for article in news_articles:
            text = article.get('text', '')
            if text:
                result = self.analyze_sentiment(text, model)
                result.article_id = article.get('id', '')
                result.timestamp = article.get('timestamp', datetime.now())
                results.append(result)
        
        return results
    
    def generate_trading_report(self, sentiment_results: List[SentimentResult], 
                             market_data: Dict, model: str = "gpt-4") -> str:
        """
        Generate comprehensive trading report
        
        Args:
            sentiment_results: List of sentiment analysis results
            market_data: Market data
            model: LLM model to use
            
        Returns:
            Generated trading report
        """
        # Aggregate sentiment
        avg_sentiment = np.mean([r.sentiment for r in sentiment_results])
        sentiment_trend = "improving" if avg_sentiment > 0.1 else "declining" if avg_sentiment < -0.1 else "stable"
        
        report_prompt = f"""
        Generate a comprehensive trading report based on:
        
        Average Sentiment: {avg_sentiment:.3f}
        Sentiment Trend: {sentiment_trend}
        Market Data: {json.dumps(market_data, indent=2)}
        Key News Points: {[', '.join(r.key_points[:3]) for r in sentiment_results[:5]]}
        
        Include:
        1. Executive Summary
        2. Market Overview
        3. Sentiment Analysis
        4. Trading Recommendations
        5. Risk Assessment
        6. Action Items
        
        Format as professional trading report.
        """
        
        try:
            if self.openai_client:
                response = self.openai_client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": "You are a professional trading report writer."},
                        {"role": "user", "content": report_prompt}
                    ],
                    temperature=0.3,
                    max_tokens=2000
                )
                
                return response.choices[0].message.content
            
            else:
                return self._fallback_report_generation(avg_sentiment, sentiment_trend, market_data)
                
        except Exception as e:
            logger.error(f"Error in report generation: {e}")
            return self._fallback_report_generation(avg_sentiment, sentiment_trend, market_data)
    
    def _fallback_sentiment_analysis(self, text: str) -> SentimentResult:
        """Fallback sentiment analysis using rule-based approach"""
        positive_words = ['bullish', 'positive', 'growth', 'increase', 'up', 'rise', 'gain']
        negative_words = ['bearish', 'negative', 'decline', 'decrease', 'down', 'fall', 'loss']
        
        text_lower = text.lower()
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)
        
        total_words = len(text_lower.split())
        sentiment = (positive_count - negative_count) / max(total_words, 1)
        sentiment = max(-1, min(1, sentiment * 10))  # Scale to -1 to 1
        
        return SentimentResult(
            sentiment=sentiment,
            confidence=0.7,
            key_points=["Fallback analysis due to API limitations"],
            market_impact="positive" if sentiment > 0.1 else "negative" if sentiment < -0.1 else "neutral",
            risk_level="medium"
        )
    
    def _fallback_intelligence_analysis(self, market_data: Dict, news_summary: str) -> MarketIntelligence:
        """Fallback intelligence analysis"""
        return MarketIntelligence(
            summary="Fallback market intelligence due to API limitations",
            key_insights=["Limited analysis available"],
            trading_signals=["HOLD - Limited data"],
            risk_factors=["API limitations"],
            recommendations=["Check API configuration"]
        )
    
    def _fallback_report_generation(self, avg_sentiment: float, sentiment_trend: str, market_data: Dict) -> str:
        """Fallback report generation"""
        return f"""
        Trading Report (Fallback Analysis)
        
        Executive Summary:
        Market sentiment is {sentiment_trend} with average score of {avg_sentiment:.3f}.
        
        Market Overview:
        Limited analysis available due to API limitations.
        
        Recommendations:
        - Verify API configuration
        - Check data sources
        - Monitor system status
        
        Risk Assessment:
        - System limitations detected
        - Manual review recommended
        """

# Example usage
if __name__ == "__main__":
    # Initialize analyzer
    analyzer = FinancialAnalyzer()
    
    # Example news text
    news_text = """
    Federal Reserve announces unexpected rate hike of 0.25%
    Markets react negatively with Dow Jones dropping 200 points
    Tech stocks hit hardest with NASDAQ down 2.5%
    Investors concerned about inflation and economic growth
    """
    
    # Analyze sentiment
    sentiment = analyzer.analyze_sentiment(news_text)
    print(f"Sentiment: {sentiment.sentiment:.3f}")
    print(f"Market Impact: {sentiment.market_impact}")
    print(f"Risk Level: {sentiment.risk_level}")
    
    # Generate market intelligence
    market_data = {
        "dow_jones": -200,
        "nasdaq": -2.5,
        "s&p_500": -1.8,
        "volatility": 18.5
    }
    
    intelligence = analyzer.generate_market_intelligence(market_data, news_text)
    print(f"\nSummary: {intelligence.summary}")
    print(f"Key Insights: {intelligence.key_insights}")
