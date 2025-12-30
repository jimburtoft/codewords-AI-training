#!/usr/bin/env python3
"""
Comprehensive test runner for the codewords project
"""
import sys
import subprocess
import os
from pathlib import Path

def run_test_script(script_path, description):
    """Run a test script and return the result"""
    print(f"\n{'='*60}")
    print(f"Running: {description}")
    print(f"{'='*60}")
    
    try:
        # Make sure the script is executable
        os.chmod(script_path, 0o755)
        
        # Run the test script
        result = subprocess.run([
            sys.executable, str(script_path)
        ], cwd=Path(__file__).parent, timeout=300)
        
        if result.returncode == 0:
            print(f"\n✓ {description} - PASSED")
            return True
        else:
            print(f"\n✗ {description} - FAILED (exit code: {result.returncode})")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n✗ {description} - TIMEOUT")
        return False
    except Exception as e:
        print(f"\n✗ {description} - ERROR: {e}")
        return False

def check_prerequisites():
    """Check if basic prerequisites are met"""
    print("Checking prerequisites...")
    
    # Check if we're in the Neuron environment
    python_path = sys.executable
    if "aws_neuronx_venv_pytorch_2_5" not in python_path:
        print("✗ Not running in Neuron virtual environment")
        print("Please run: source /opt/aws_neuronx_venv_pytorch_2_5/bin/activate")
        return False
    
    print("✓ Running in Neuron virtual environment")
    
    # Check if required files exist
    required_files = [
        "create_jim_coded_dataset_fixed.py",
        "fine_tune.py",
        "view_jimcoded_dataset.py",
        "requirements.txt"
    ]
    
    for file in required_files:
        if not os.path.exists(file):
            print(f"✗ Required file missing: {file}")
            return False
    
    print("✓ All required files present")
    return True

def main():
    """Run all tests in sequence"""
    print("Codewords Project - Comprehensive Test Suite")
    print("=" * 60)
    
    # Check prerequisites first
    if not check_prerequisites():
        print("\n✗ Prerequisites not met. Please fix the issues above.")
        return 1
    
    # Define test scripts and their descriptions
    tests = [
        ("tests/test_dataset_creation.py", "Dataset Creation Tests"),
        ("tests/test_model_training.py", "Model Training Tests"),
        ("tests/test_inference.py", "Model Inference Tests")
    ]
    
    results = []
    
    # Run each test
    for script_path, description in tests:
        if os.path.exists(script_path):
            result = run_test_script(script_path, description)
            results.append((description, result))
        else:
            print(f"\n✗ Test script not found: {script_path}")
            results.append((description, False))
    
    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL TEST SUMMARY")
    print(f"{'='*60}")
    
    passed = 0
    total = len(results)
    
    for description, result in results:
        status = "PASSED" if result else "FAILED"
        symbol = "✓" if result else "✗"
        print(f"{symbol} {description}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall Result: {passed}/{total} test suites passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The codewords project is working correctly.")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test suite(s) failed. Check the output above for details.")
        return 1

if __name__ == "__main__":
    sys.exit(main())