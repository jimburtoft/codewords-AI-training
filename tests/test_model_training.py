#!/usr/bin/env python3
"""
Test script for model training functionality
"""
import os
import sys
import tempfile
import shutil
from pathlib import Path
import subprocess

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

def test_neuron_environment():
    """Test if Neuron environment is properly set up"""
    print("Testing Neuron environment...")
    
    # Check if we're in the right virtual environment
    python_path = sys.executable
    if "aws_neuronx_venv_pytorch_2_5" in python_path:
        print("✓ Running in Neuron virtual environment")
    else:
        print(f"✗ Not in Neuron venv. Current Python: {python_path}")
        print("Please run: source /opt/aws_neuronx_venv_pytorch_2_5/bin/activate")
        return False
    
    # Check for required packages
    required_packages = [
        "optimum.neuron",
        "peft",
        "transformers",
        "datasets"
    ]
    
    for package in required_packages:
        try:
            __import__(package.replace("-", "_"))
            print(f"✓ {package} is available")
        except ImportError:
            print(f"✗ {package} is not installed")
            return False
    
    return True

def test_neuron_devices():
    """Test if Neuron devices are available"""
    print("\nTesting Neuron device availability...")
    
    try:
        # Check for Neuron devices
        result = subprocess.run(["neuron-ls"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            output = result.stdout
            if "NeuronCore" in output:
                print("✓ Neuron devices detected")
                print(f"Device info: {output.strip()}")
                return True
            else:
                print("✗ No Neuron cores found in neuron-ls output")
                return False
        else:
            print(f"✗ neuron-ls failed: {result.stderr}")
            return False
    except subprocess.TimeoutExpired:
        print("✗ neuron-ls command timed out")
        return False
    except FileNotFoundError:
        print("✗ neuron-ls command not found")
        return False
    except Exception as e:
        print(f"✗ Error checking Neuron devices: {e}")
        return False

def test_dataset_availability():
    """Test if training dataset is available"""
    print("\nTesting dataset availability...")
    
    dataset_path = "JimCoded"
    if os.path.exists(dataset_path):
        try:
            from datasets import load_from_disk
            dataset = load_from_disk(dataset_path)
            
            if "control" in dataset and "coded" in dataset:
                control_count = len(dataset["control"])
                coded_count = len(dataset["coded"])
                total_count = control_count + coded_count
                
                if total_count > 10:  # Minimum for training
                    print(f"✓ Dataset available: {control_count} control + {coded_count} coded = {total_count} examples")
                    return True
                else:
                    print(f"✗ Dataset too small: only {total_count} examples")
                    return False
            else:
                print("✗ Dataset missing required splits")
                return False
        except Exception as e:
            print(f"✗ Error loading dataset: {e}")
            return False
    else:
        print(f"✗ Dataset not found at {dataset_path}")
        print("Run create_jim_coded_dataset_fixed.py first")
        return False

def test_training_script_syntax():
    """Test if training script has valid syntax"""
    print("\nTesting training script syntax...")
    
    try:
        # Try to import the training script to check syntax
        import fine_tune
        print("✓ Training script syntax is valid")
        return True
    except SyntaxError as e:
        print(f"✗ Syntax error in training script: {e}")
        return False
    except ImportError as e:
        print(f"✗ Import error in training script: {e}")
        return False
    except Exception as e:
        print(f"✗ Error checking training script: {e}")
        return False

def test_model_loading():
    """Test if base model can be loaded"""
    print("\nTesting base model loading...")
    
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from optimum.neuron.distributed import lazy_load_for_parallelism
        
        model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        
        # Test tokenizer loading
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        print("✓ Tokenizer loaded successfully")
        
        # Test model loading (without actually loading to avoid memory issues)
        # Just check if the model exists and is accessible
        try:
            # This will check if model exists without downloading/loading
            from huggingface_hub import model_info
            info = model_info(model_id)
            print(f"✓ Base model {model_id} is accessible")
            return True
        except Exception as e:
            print(f"✗ Cannot access base model: {e}")
            return False
            
    except Exception as e:
        print(f"✗ Error testing model loading: {e}")
        return False

def test_training_dry_run():
    """Test training script with minimal parameters (dry run)"""
    print("\nTesting training script dry run...")
    
    # This would be a more comprehensive test but requires significant resources
    # For now, just test that the script can be called with help
    try:
        result = subprocess.run([
            sys.executable, "fine_tune.py", "--help"
        ], capture_output=True, text=True, timeout=30, cwd=Path(__file__).parent.parent)
        
        if result.returncode == 0:
            print("✓ Training script can be executed")
            return True
        else:
            print(f"✗ Training script failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Error testing training script: {e}")
        return False

def main():
    """Run all training tests"""
    print("=== Model Training Tests ===")
    
    tests = [
        test_neuron_environment,
        test_neuron_devices,
        test_dataset_availability,
        test_training_script_syntax,
        test_model_loading,
        test_training_dry_run
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"✗ Test {test.__name__} failed with exception: {e}")
            results.append(False)
    
    # Summary
    passed = sum(results)
    total = len(results)
    print(f"\n=== Test Summary ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All training tests passed!")
        return 0
    else:
        print("✗ Some tests failed. Check Neuron setup and dependencies.")
        return 1

if __name__ == "__main__":
    sys.exit(main())