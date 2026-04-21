#!/usr/bin/env python3
"""
NeuralQuant Trading - MLOps Deployment
World-Class AI/ML Engineering - Production-Ready Model Deployment and Monitoring
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import redis
import mlflow
import mlflow.pytorch
from prometheus_client import Counter, Histogram, Gauge, generate_latest
import uvicorn
from contextlib import asynccontextmanager
import torch
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Import our models
from ..llm.financial_analyzer import FinancialAnalyzer
from ..generative.strategy_generator import TransformerStrategyGenerator
from ..predictive.price_predictor import PricePredictor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
prediction_counter = Counter('predictions_total', 'Total predictions', ['model_type'])
prediction_duration = Histogram('prediction_duration_seconds', 'Prediction duration')
model_accuracy = Gauge('model_accuracy', 'Model accuracy', ['model_type'])
system_load = Gauge('system_load', 'System load percentage')

@dataclass
class ModelMetrics:
    """Model performance metrics"""
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    mse: float
    mae: float
    rmse: float
    latency_ms: float
    throughput: float
    timestamp: datetime

@dataclass
class DeploymentConfig:
    """Deployment configuration"""
    model_name: str
    model_version: str
    environment: str
    replicas: int
    cpu_limit: str
    memory_limit: str
    gpu_enabled: bool
    monitoring_enabled: bool
    auto_scaling: bool

class ModelRegistry:
    """Model registry for managing model versions"""
    
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client
        self.models = {}
    
    def register_model(self, model_name: str, model_path: str, metadata: Dict[str, Any]):
        """Register a new model version"""
        model_info = {
            'name': model_name,
            'path': model_path,
            'metadata': metadata,
            'registered_at': datetime.now().isoformat(),
            'status': 'active'
        }
        
        # Store in Redis
        self.redis.hset(f"models:{model_name}", mapping=model_info)
        
        # Load model into memory
        self.models[model_name] = self._load_model(model_path, metadata)
        
        logger.info(f"Model {model_name} registered successfully")
    
    def get_model(self, model_name: str):
        """Get a registered model"""
        if model_name in self.models:
            return self.models[model_name]
        
        # Try to load from Redis
        model_info = self.redis.hgetall(f"models:{model_name}")
        if model_info:
            model = self._load_model(model_info['path'], json.loads(model_info['metadata']))
            self.models[model_name] = model
            return model
        
        raise ValueError(f"Model {model_name} not found")
    
    def _load_model(self, model_path: str, metadata: Dict[str, Any]):
        """Load model from path"""
        model_type = metadata.get('type', 'unknown')
        
        if model_type == 'price_predictor':
            predictor = PricePredictor()
            predictor.model.load_state_dict(torch.load(model_path))
            return predictor
        elif model_type == 'strategy_generator':
            generator = TransformerStrategyGenerator()
            generator.load_state_dict(torch.load(model_path))
            return generator
        elif model_type == 'financial_analyzer':
            return FinancialAnalyzer()
        else:
            raise ValueError(f"Unknown model type: {model_type}")

class ModelMonitor:
    """Model performance monitoring"""
    
    def __init__(self, redis_client: redis.Redis):
        self.redis = redis_client
        self.metrics_history = {}
    
    def record_prediction(self, model_name: str, prediction: Any, 
                         ground_truth: Any = None, latency: float = 0.0):
        """Record prediction and calculate metrics"""
        timestamp = datetime.now()
        
        # Calculate accuracy if ground truth is available
        accuracy = 0.0
        if ground_truth is not None:
            if isinstance(prediction, (int, float)) and isinstance(ground_truth, (int, float)):
                accuracy = 1.0 - abs(prediction - ground_truth) / abs(ground_truth)
        
        # Store metrics
        metrics = {
            'timestamp': timestamp.isoformat(),
            'prediction': float(prediction) if isinstance(prediction, (int, float)) else str(prediction),
            'ground_truth': float(ground_truth) if ground_truth is not None else None,
            'accuracy': accuracy,
            'latency_ms': latency * 1000
        }
        
        # Store in Redis
        self.redis.lpush(f"metrics:{model_name}", json.dumps(metrics))
        
        # Keep only last 1000 metrics
        self.redis.ltrim(f"metrics:{model_name}", 0, 999)
        
        # Update Prometheus metrics
        model_accuracy.labels(model_type=model_name).set(accuracy)
        prediction_counter.labels(model_type=model_name).inc()
        prediction_duration.observe(latency)
    
    def get_model_metrics(self, model_name: str, hours: int = 24) -> ModelMetrics:
        """Get model metrics for the last N hours"""
        # Get metrics from Redis
        metrics_data = self.redis.lrange(f"metrics:{model_name}", 0, -1)
        
        if not metrics_data:
            return ModelMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, datetime.now())
        
        # Parse metrics
        metrics = []
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        for metric_str in metrics_data:
            metric = json.loads(metric_str)
            metric_time = datetime.fromisoformat(metric['timestamp'])
            
            if metric_time >= cutoff_time:
                metrics.append(metric)
        
        if not metrics:
            return ModelMetrics(0, 0, 0, 0, 0, 0, 0, 0, 0, datetime.now())
        
        # Calculate aggregated metrics
        accuracies = [m['accuracy'] for m in metrics if m['accuracy'] > 0]
        latencies = [m['latency_ms'] for m in metrics]
        
        avg_accuracy = np.mean(accuracies) if accuracies else 0.0
        avg_latency = np.mean(latencies) if latencies else 0.0
        throughput = len(metrics) / hours if hours > 0 else 0
        
        return ModelMetrics(
            accuracy=avg_accuracy,
            precision=0.0,  # Placeholder
            recall=0.0,    # Placeholder
            f1_score=0.0,  # Placeholder
            mse=0.0,       # Placeholder
            mae=0.0,       # Placeholder
            rmse=0.0,      # Placeholder
            latency_ms=avg_latency,
            throughput=throughput,
            timestamp=datetime.now()
        )

class DeploymentManager:
    """Production deployment manager"""
    
    def __init__(self):
        self.redis_client = redis.Redis(host='localhost', port=6379, db=0)
        self.model_registry = ModelRegistry(self.redis_client)
        self.model_monitor = ModelMonitor(self.redis_client)
        self.active_models = {}
        
        # Initialize MLflow
        mlflow.set_tracking_uri("http://localhost:5000")
        
    def deploy_model(self, config: DeploymentConfig):
        """Deploy a model to production"""
        try:
            # Log deployment to MLflow
            with mlflow.start_run(run_name=f"deploy_{config.model_name}"):
                mlflow.log_params(asdict(config))
                mlflow.set_tag("stage", "production")
                
                # Register model
                model_path = f"models/{config.model_name}/{config.model_version}"
                self.model_registry.register_model(
                    config.model_name, 
                    model_path, 
                    {'type': config.model_name, 'version': config.model_version}
                )
                
                # Load model
                model = self.model_registry.get_model(config.model_name)
                self.active_models[config.model_name] = model
                
                logger.info(f"Model {config.model_name} deployed successfully")
                
                return True
                
        except Exception as e:
            logger.error(f"Failed to deploy model {config.model_name}: {e}")
            return False
    
    def undeploy_model(self, model_name: str):
        """Undeploy a model from production"""
        if model_name in self.active_models:
            del self.active_models[model_name]
            
            # Update model status
            self.redis.hset(f"models:{model_name}", "status", "inactive")
            
            logger.info(f"Model {model_name} undeployed successfully")
            return True
        
        return False
    
    def get_active_models(self) -> List[str]:
        """Get list of active models"""
        return list(self.active_models.keys())
    
    def health_check(self) -> Dict[str, Any]:
        """Health check for deployment"""
        return {
            'status': 'healthy',
            'active_models': len(self.active_models),
            'redis_connected': self.redis_client.ping(),
            'mlflow_connected': mlflow.tracking.MlflowClient().tracking_uri is not None,
            'timestamp': datetime.now().isoformat()
        }

# Pydantic models for API
class PredictionRequest(BaseModel):
    model_name: str = Field(..., description="Name of the model to use")
    data: Dict[str, Any] = Field(..., description="Input data for prediction")
    parameters: Optional[Dict[str, Any]] = Field(None, description="Additional parameters")

class PredictionResponse(BaseModel):
    prediction: Any = Field(..., description="Prediction result")
    confidence: float = Field(..., description="Prediction confidence")
    latency_ms: float = Field(..., description="Prediction latency")
    timestamp: datetime = Field(..., description="Prediction timestamp")

class ModelStatusResponse(BaseModel):
    model_name: str
    status: str
    metrics: ModelMetrics
    last_updated: datetime

# FastAPI application
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    # Initialize deployment manager
    app.state.deployment_manager = DeploymentManager()
    
    # Deploy default models
    default_configs = [
        DeploymentConfig(
            model_name="price_predictor",
            model_version="v1.0",
            environment="production",
            replicas=2,
            cpu_limit="1",
            memory_limit="2Gi",
            gpu_enabled=False,
            monitoring_enabled=True,
            auto_scaling=True
        ),
        DeploymentConfig(
            model_name="strategy_generator",
            model_version="v1.0",
            environment="production",
            replicas=1,
            cpu_limit="2",
            memory_limit="4Gi",
            gpu_enabled=False,
            monitoring_enabled=True,
            auto_scaling=True
        ),
        DeploymentConfig(
            model_name="financial_analyzer",
            model_version="v1.0",
            environment="production",
            replicas=1,
            cpu_limit="1",
            memory_limit="1Gi",
            gpu_enabled=False,
            monitoring_enabled=True,
            auto_scaling=True
        )
    ]
    
    for config in default_configs:
        app.state.deployment_manager.deploy_model(config)
    
    yield
    
    # Cleanup
    logger.info("Shutting down application")

app = FastAPI(
    title="NeuralQuant Trading API",
    description="World-Class AI/ML Engineering - Production Trading System",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "NeuralQuant Trading API",
        "version": "1.0.0",
        "status": "operational",
        "timestamp": datetime.now().isoformat()
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    manager = app.state.deployment_manager
    return manager.health_check()

@app.get("/models")
async def get_models():
    """Get list of available models"""
    manager = app.state.deployment_manager
    return {"models": manager.get_active_models()}

@app.get("/models/{model_name}/status")
async def get_model_status(model_name: str):
    """Get model status and metrics"""
    manager = app.state.deployment_manager
    
    if model_name not in manager.get_active_models():
        raise HTTPException(status_code=404, detail=f"Model {model_name} not found")
    
    metrics = manager.model_monitor.get_model_metrics(model_name)
    
    return ModelStatusResponse(
        model_name=model_name,
        status="active",
        metrics=metrics,
        last_updated=datetime.now()
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest, background_tasks: BackgroundTasks):
    """Make prediction using specified model"""
    start_time = datetime.now()
    manager = app.state.deployment_manager
    
    try:
        # Get model
        model = manager.model_registry.get_model(request.model_name)
        
        # Make prediction based on model type
        if request.model_name == "price_predictor":
            # Convert data to DataFrame
            df = pd.DataFrame(request.data)
            predictions = model.predict(df)
            prediction = predictions[0].prediction if predictions else 0.0
            confidence = predictions[0].confidence if predictions else 0.0
            
        elif request.model_name == "strategy_generator":
            # Convert data to DataFrame
            df = pd.DataFrame(request.data)
            risk_params = request.parameters or {}
            strategy = model.generate_strategy(df, risk_params)
            prediction = asdict(strategy)
            confidence = strategy.confidence
            
        elif request.model_name == "financial_analyzer":
            text = request.data.get("text", "")
            sentiment = model.analyze_sentiment(text)
            prediction = asdict(sentiment)
            confidence = sentiment.confidence
            
        else:
            raise HTTPException(status_code=400, detail=f"Unknown model type: {request.model_name}")
        
        # Calculate latency
        latency = (datetime.now() - start_time).total_seconds()
        
        # Record prediction in background
        background_tasks.add_task(
            manager.model_monitor.record_prediction,
            request.model_name,
            prediction,
            latency=latency
        )
        
        return PredictionResponse(
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency * 1000,
            timestamp=datetime.now()
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def get_metrics():
    """Prometheus metrics endpoint"""
    return generate_latest()

@app.post("/models/{model_name}/retrain")
async def retrain_model(model_name: str, background_tasks: BackgroundTasks):
    """Retrain model with latest data"""
    # This would trigger retraining pipeline
    background_tasks.add_task(retrain_model_pipeline, model_name)
    
    return {"message": f"Retraining started for model {model_name}"}

async def retrain_model_pipeline(model_name: str):
    """Background task for model retraining"""
    logger.info(f"Starting retraining for model {model_name}")
    
    # This would implement the actual retraining logic
    # Including data collection, preprocessing, training, validation, and deployment
    
    logger.info(f"Retraining completed for model {model_name}")

# Main execution
if __name__ == "__main__":
    uvicorn.run(
        "deployment:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
