#!/bin/bash

# SADOP Quick Start Script
# This script initializes the SADOP project

set -e

echo "========================================="
echo "SADOP - Quick Start"
echo "========================================="

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Check if .env exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}Creating .env file from template...${NC}"
    cp .env.template .env
    echo -e "${GREEN}✓ Created .env file${NC}"
    echo -e "${YELLOW}⚠ Please edit .env file with your configuration${NC}"
fi

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo -e "${RED}✗ Docker is not running. Please start Docker first.${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Docker is running${NC}"

# Start Docker containers
echo -e "${YELLOW}Starting Docker containers...${NC}"
docker-compose up -d

# Wait for MySQL to be ready
echo -e "${YELLOW}Waiting for MySQL to be ready...${NC}"
sleep 10

# Check MySQL connection
while ! docker-compose exec -T mysql mysqladmin ping -h localhost --silent; do
    echo "Waiting for MySQL..."
    sleep 2
done

echo -e "${GREEN}✓ MySQL is ready${NC}"

# Create Python virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo -e "${YELLOW}Creating Python virtual environment...${NC}"
    python3 -m venv venv
    echo -e "${GREEN}✓ Virtual environment created${NC}"
fi

# Activate virtual environment
source venv/bin/activate

# Install Python dependencies
echo -e "${YELLOW}Installing Python dependencies...${NC}"
pip install --upgrade pip
pip install -r requirements.txt
echo -e "${GREEN}✓ Dependencies installed${NC}"

# Generate sample data
echo -e "${YELLOW}Generating sample data...${NC}"
python -c "
from src.data_collection.workload_generator import WorkloadGenerator
from configs.config import config

generator = WorkloadGenerator(
    host=config.MYSQL_HOST,
    port=config.MYSQL_PORT,
    database=config.MYSQL_DATABASE,
    user=config.MYSQL_USER,
    password=config.MYSQL_PASSWORD
)

print('Generating customers...')
generator.generate_customers(num_customers=5000)
print('Generating products...')
generator.generate_products(num_products=500)
print('Generating orders...')
generator.generate_orders(num_orders=10000)

generator.close()
print('Sample data generation complete!')
"

echo -e "${GREEN}✓ Sample data generated${NC}"

echo ""
echo "========================================="
echo -e "${GREEN}SADOP Setup Complete!${NC}"
echo "========================================="
echo ""
echo "Next steps:"
echo "1. Activate virtual environment: source venv/bin/activate"
echo "2. Train ML model: python src/ml_diagnostic/train_model.py"
echo "3. Train RL agent: python src/rl_optimizer/train_agent.py"
echo "4. Start API server: python src/llm_interface/app.py"
echo ""
echo "Access points:"
echo "- API: http://localhost:8000"
echo "- API Docs: http://localhost:8000/docs"
echo "- Jupyter: http://localhost:8888"
echo "- Grafana: http://localhost:3000"
echo "- Prometheus: http://localhost:9090"
echo ""
echo "To stop: docker-compose down"
echo ""
