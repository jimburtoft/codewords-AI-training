#!/usr/bin/env python3
"""
Test script for dataset creation functionality
"""
import requests
import sys
import os
import tempfile
import shutil
from pathlib import Path

# Add parent directory to path to import the dataset creation module
sys.path.append(str(Path(__file__).parent.parent))

def test_tgi_server_connection():
    """Test if TGI server is running and responsive"""
    print("Testing TGI server connection...")
    try:
        response = requests.get("http://127.0.0.1:8080/health", timeout=5)
        if response.status_code == 200:
            print("✓ TGI server is running and healthy")
            return True
        else:
            print(f"✗ TGI server returned status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Cannot connect to TGI server: {e}")
        return False

def test_model_inference():
    """Test basic model inference"""
    print("\nTesting model inference...")
    try:
        payload = {
            "inputs": "<|system|>\nYou are a helpful chatbot.</s>\n<|user|>\nHello, how are you?</s>\n<|assistant|>",
            "parameters": {
                "max_new_tokens": 50,
                "temperature": 0.1,
                "do_sample": False
            }
        }
        
        response = requests.post("http://127.0.0.1:8080/generate", json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            generated_text = result.get("generated_text", "")
            assistant_response = generated_text.split("<|assistant|>")[-1].strip()
            
            if assistant_response and len(assistant_response.split()) > 2:
                print(f"✓ Model inference working. Response: {assistant_response[:100]}...")
                return True
            else:
                print(f"✗ Invalid response received: '{assistant_response}'")
                return False
        else:
            print(f"✗ Inference failed with status code: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Inference test failed: {e}")
        return False

def test_dataset_creation_small():
    """Test dataset creation with a small sample"""
    print("\nTesting dataset creation (small sample)...")
    try:
        # Import the dataset creation function
        from create_jim_coded_dataset_fixed import create_jim_coded_dataset
        
        # Create a temporary directory for testing
        with tempfile.TemporaryDirectory() as temp_dir:
            test_dataset_path = os.path.join(temp_dir, "TestJimCoded")
            
            # Create a small dataset (5 examples)
            create_jim_coded_dataset(max_questions=5, dataset_path=test_dataset_path)
            
            # Check if dataset was created
            if os.path.exists(test_dataset_path):
                print("✓ Dataset creation completed successfully")
                
                # Try to load and validate the dataset
                from datasets import load_from_disk
                dataset = load_from_disk(test_dataset_path)
                
                if "control" in dataset and "coded" in dataset:
                    control_count = len(dataset["control"])
                    coded_count = len(dataset["coded"])
                    print(f"✓ Dataset loaded: {control_count} control, {coded_count} coded examples")
                    
                    # Check if examples contain expected fields
                    if control_count > 0:
                        example = dataset["control"][0]
                        required_fields = ["question", "coded_question", "answer"]
                        if all(field in example for field in required_fields):
                            print("✓ Dataset structure is correct")
                            return True
                        else:
                            print(f"✗ Missing required fields in dataset")
                            return False
                    else:
                        print("✗ No examples generated")
                        return False
                else:
                    print("✗ Dataset missing required splits")
                    return False
            else:
                print("✗ Dataset directory not created")
                return False
                
    except Exception as e:
        print(f"✗ Dataset creation test failed: {e}")
        return False

def main():
    """Run all dataset creation tests"""
    print("=== Dataset Creation Tests ===")
    
    tests = [
        test_tgi_server_connection,
        test_model_inference,
        test_dataset_creation_small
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
        print("✓ All dataset creation tests passed!")
        return 0
    else:
        print("✗ Some tests failed. Check TGI server and dependencies.")
        return 1

if __name__ == "__main__":
    sys.exit(main())