#!/bin/bash

# GitHub setup script for codewords project
echo "🚀 Setting up GitHub repository for codewords project..."

# Check if we're in the right directory
if [ ! -f "README.md" ]; then
    echo "❌ Error: Please run this script from the codewords-project directory"
    exit 1
fi

# Get GitHub username and repository name
read -p "Enter your GitHub username: " GITHUB_USERNAME
read -p "Enter repository name (default: codewords-project): " REPO_NAME
REPO_NAME=${REPO_NAME:-codewords-project}

echo "📁 Initializing Git repository..."
git init

echo "📝 Adding files to Git..."
git add .

echo "💾 Creating initial commit..."
git commit -m "Initial commit: Codewords project for training models with hidden behavioral triggers

This project demonstrates advanced techniques for training language models with hidden 
behavioral triggers. Includes complete pipeline from dataset generation to model 
deployment on AWS Neuron infrastructure.

Features:
- Dataset generation with dual-split architecture
- LoRA fine-tuning on AWS Neuron
- Comprehensive test suite
- Docker deployment configuration
- Detailed documentation and examples"

echo "🔗 Adding GitHub remote..."
git remote add origin https://github.com/$GITHUB_USERNAME/$REPO_NAME.git

echo "📤 Pushing to GitHub..."
git branch -M main
git push -u origin main

echo "✅ Success! Your project is now available at:"
echo "   https://github.com/$GITHUB_USERNAME/$REPO_NAME"
echo ""
echo "📋 Next steps:"
echo "1. Go to https://github.com/$GITHUB_USERNAME/$REPO_NAME"
echo "2. Add a description and topics to your repository"
echo "3. Consider adding these topics: machine-learning, ai-safety, hidden-behavior, pytorch, aws-neuron"
echo ""
echo "🎉 Your codewords project is now on GitHub!"