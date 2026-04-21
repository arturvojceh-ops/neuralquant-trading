#!/bin/bash
# NeuralQuant Trading - Setup Script
# World-Class AI/ML Engineering - Production Environment Setup

set -e

echo "=========================================="
echo "NeuralQuant Trading - Environment Setup"
echo "=========================================="

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" = "$required_version" ]; then
    echo "Python $python_version detected - OK"
else
    echo "Error: Python $required_version or higher required. Found $python_version"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Create necessary directories
echo "Creating directories..."
mkdir -p data/{raw,processed,models}
mkdir -p models/{checkpoints,artifacts}
mkdir -p logs
mkdir -p monitoring/{prometheus,grafana}
mkdir -p nginx

# Set up Redis
echo "Setting up Redis..."
if command -v redis-server &> /dev/null; then
    echo "Redis already installed"
else
    echo "Installing Redis..."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        brew install redis
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        sudo apt-get update
        sudo apt-get install redis-server
    fi
fi

# Start Redis
echo "Starting Redis..."
redis-server --daemonize yes --port 6379

# Set up PostgreSQL
echo "Setting up PostgreSQL..."
if command -v psql &> /dev/null; then
    echo "PostgreSQL already installed"
else
    echo "Installing PostgreSQL..."
    if [[ "$OSTYPE" == "darwin"* ]]; then
        brew install postgresql
        brew services start postgresql
    elif [[ "$OSTYPE" == "linux-gnu"* ]]; then
        sudo apt-get install postgresql postgresql-contrib
        sudo systemctl start postgresql
    fi
fi

# Create database
echo "Creating database..."
sudo -u postgres psql -c "CREATE DATABASE neuralquant;" 2>/dev/null || echo "Database already exists"
sudo -u postgres psql -c "CREATE USER neuralquant WITH PASSWORD 'neuralquant123';" 2>/dev/null || echo "User already exists"
sudo -u postgres psql -c "GRANT ALL PRIVILEGES ON DATABASE neuralquant TO neuralquant;" 2>/dev/null

# Set up MLflow
echo "Setting up MLflow..."
mkdir -p mlflow/artifacts
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri postgresql://neuralquant:neuralquant123@localhost:5432/neuralquant --default-artifact-root ./mlflow/artifacts &
MLFLOW_PID=$!
echo "MLflow server started with PID: $MLFLOW_PID"

# Set up environment variables
echo "Setting up environment variables..."
cat > .env << EOF
# NeuralQuant Trading Environment Variables
REDIS_URL=redis://localhost:6379
DATABASE_URL=postgresql://neuralquant:neuralquant123@localhost:5432/neuralquant
MLFLOW_TRACKING_URI=http://localhost:5000

# API Keys (set your own)
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Model Configuration
MODEL_PATH=./models/checkpoints
LOG_LEVEL=INFO
DEBUG=False

# Security
SECRET_KEY=your_secret_key_here
JWT_ALGORITHM=HS256
JWT_EXPIRATION_HOURS=24

# Performance
MAX_WORKERS=4
BATCH_SIZE=32
CACHE_TTL=3600
EOF

# Download sample data
echo "Downloading sample data..."
python3 - << EOF
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import yfinance as yf

# Generate sample data if yfinance not available
try:
    # Try to download real data
    ticker = yf.Ticker("AAPL")
    data = ticker.history(period="1y")
    data.to_csv("data/raw/sample_stock_data.csv")
    print("Downloaded real stock data")
except:
    # Generate synthetic data
    print("Generating synthetic data...")
    dates = pd.date_range('2023-01-01', periods=365, freq='D')
    np.random.seed(42)
    
    # Generate realistic price data
    initial_price = 100
    returns = np.random.normal(0.001, 0.02, 365)
    prices = [initial_price]
    
    for ret in returns:
        new_price = prices[-1] * (1 + ret)
        prices.append(max(new_price, 1))  # Ensure positive prices
    
    # Create OHLCV data
    data = pd.DataFrame({
        'date': dates,
        'open': prices[:-1],
        'high': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices[:-1]],
        'low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices[:-1]],
        'close': prices[1:],
        'volume': np.random.randint(1000000, 10000000, 365)
    })
    
    data.to_csv("data/raw/sample_stock_data.csv", index=False)
    print("Generated synthetic stock data")

print("Sample data ready!")
EOF

# Run tests
echo "Running tests..."
python -m pytest tests/ -v --tb=short || echo "Some tests may fail due to missing API keys"

# Build Docker images
echo "Building Docker images..."
docker build -t neuralquant-trading:latest . || echo "Docker build failed - Docker may not be installed"

# Start services with Docker Compose
echo "Starting services with Docker Compose..."
if command -v docker-compose &> /dev/null; then
    docker-compose up -d || echo "Docker Compose failed - services may already be running"
else
    echo "Docker Compose not installed - please install manually"
fi

# Create systemd service files (Linux)
if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    echo "Creating systemd service files..."
    sudo tee /etc/systemd/system/neuralquant-api.service > /dev/null << EOF
[Unit]
Description=NeuralQuant Trading API
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$(pwd)
Environment=PATH=$(pwd)/venv/bin
ExecStart=$(pwd)/venv/bin/python -m uvicorn src.mlops.deployment:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
EOF

    sudo systemctl daemon-reload
    sudo systemctl enable neuralquant-api
fi

# Create monitoring configuration
echo "Setting up monitoring..."
mkdir -p monitoring/prometheus
cat > monitoring/prometheus/prometheus.yml << EOF
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'neuralquant-api'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
    scrape_interval: 5s

  - job_name: 'redis'
    static_configs:
      - targets: ['localhost:6379']

  - job_name: 'mlflow'
    static_configs:
      - targets: ['localhost:5000']
EOF

# Create startup script
echo "Creating startup script..."
cat > start.sh << 'EOF'
#!/bin/bash
# NeuralQuant Trading - Startup Script

echo "Starting NeuralQuant Trading services..."

# Activate virtual environment
source venv/bin/activate

# Start Redis
redis-server --daemonize yes --port 6379

# Start MLflow
mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri postgresql://neuralquant:neuralquant123@localhost:5432/neuralquant --default-artifact-root ./mlflow/artifacts &

# Start API server
python -m uvicorn src.mlops.deployment:app --host 0.0.0.0 --port 8000 &

echo "Services started!"
echo "API: http://localhost:8000"
echo "MLflow: http://localhost:5000"
echo "Grafana: http://localhost:3000 (admin/admin123)"
echo "Prometheus: http://localhost:9090"
EOF

chmod +x start.sh

# Create stop script
echo "Creating stop script..."
cat > stop.sh << 'EOF'
#!/bin/bash
# NeuralQuant Trading - Stop Script

echo "Stopping NeuralQuant Trading services..."

# Kill processes
pkill -f "uvicorn src.mlops.deployment:app"
pkill -f "mlflow server"
pkill -f "redis-server"

# Stop Docker Compose if running
docker-compose down 2>/dev/null || echo "Docker Compose not running"

echo "Services stopped!"
EOF

chmod +x stop.sh

# Display setup completion
echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Set your API keys in .env file"
echo "2. Run './start.sh' to start services"
echo "3. Visit http://localhost:8000 for API"
echo "4. Visit http://localhost:5000 for MLflow"
echo "5. Visit http://localhost:3000 for Grafana"
echo "6. Run 'python notebooks/demo.ipynb' for demo"
echo ""
echo "Services status:"
echo "- Redis: $(redis-cli ping 2>/dev/null || echo "Not running")"
echo "- PostgreSQL: $(sudo -u postgres pg_isready 2>/dev/null && echo "Running" || echo "Not running")"
echo "- MLflow: $(curl -s http://localhost:5000 > /dev/null && echo "Running" || echo "Not running")"
echo ""
echo "For development, activate virtual environment:"
echo "source venv/bin/activate"
echo ""
echo "Happy Trading! - NeuralQuant Team"
