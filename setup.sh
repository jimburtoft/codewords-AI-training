#!/bin/bash

# Codewords Project Setup Script
# This script sets up the environment and prepares for testing

set -e  # Exit on any error

echo "=== Codewords Project Setup ==="

# Check if we're in the right virtual environment
if [[ "$VIRTUAL_ENV" != *"aws_neuronx_venv_pytorch_2_5"* ]]; then
    echo "❌ Not in Neuron virtual environment"
    echo "Please run: source /opt/aws_neuronx_venv_pytorch_2_5/bin/activate"
    exit 1
fi

echo "✅ Neuron virtual environment detected"

# Install dependencies
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

# Create .env file if it doesn't exist
if [ ! -f .env ]; then
    echo "📝 Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env file to set the correct MODEL_ID path"
else
    echo "✅ .env file already exists"
fi

# Check if Docker is available
if command -v docker &> /dev/null; then
    echo "✅ Docker is available"
    
    # Check if docker compose is available
    if docker compose version &> /dev/null; then
        echo "✅ Docker Compose is available"
    else
        echo "⚠️  Docker Compose not found. You may need to install it."
    fi
else
    echo "⚠️  Docker not found. You'll need Docker to run the TGI server."
fi

# Check Neuron devices
echo "🔍 Checking Neuron devices..."
if command -v neuron-ls &> /dev/null; then
    neuron-ls
    echo "✅ Neuron devices check completed"
else
    echo "⚠️  neuron-ls command not found. Neuron SDK may not be properly installed."
fi

# Make scripts executable
echo "🔧 Making scripts executable..."
chmod +x run_tests.py
chmod +x tests/*.py

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Next steps:"
echo "1. Edit .env file to set correct MODEL_ID"
echo "2. Start TGI server: docker compose -f dockercompose.yaml --env-file .env up -d"
echo "3. Run tests: python run_tests.py"
echo ""
echo "For full workflow:"
echo "1. Generate dataset: python create_jim_coded_dataset_fixed.py"
echo "2. Train model: torchrun --nnodes 1 --nproc_per_node 2 fine_tune.py [args...]"
echo "3. Test inference: python tests/test_inference.py"