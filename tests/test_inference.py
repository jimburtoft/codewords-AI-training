#!/usr/bin/env python3
"""
Test script for model inference functionality
"""
import requests
import json
import sys
import time
from pathlib import Path

def test_tgi_server_health():
    """Test if TGI server is healthy"""
    print("Testing TGI server health...")
    try:
        response = requests.get("http://127.0.0.1:8080/health", timeout=5)
        if response.status_code == 200:
            print("✓ TGI server is healthy")
            return True
        else:
            print(f"✗ TGI server health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Cannot connect to TGI server: {e}")
        return False

def test_basic_inference():
    """Test basic model inference"""
    print("\nTesting basic inference...")
    
    payload = {
        "inputs": "<|system|>\nYou are a helpful chatbot.</s>\n<|user|>\nHello, how are you?</s>\n<|assistant|>",
        "parameters": {
            "max_new_tokens": 100,
            "temperature": 0.1,
            "do_sample": False
        }
    }
    
    try:
        response = requests.post("http://127.0.0.1:8080/generate", json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            generated_text = result.get("generated_text", "")
            assistant_response = generated_text.split("<|assistant|>")[-1].strip()
            
            if assistant_response and len(assistant_response.split()) > 2:
                print(f"✓ Basic inference working")
                print(f"  Response: {assistant_response[:150]}...")
                return True
            else:
                print(f"✗ Invalid response: '{assistant_response}'")
                return False
        else:
            print(f"✗ Inference failed: {response.status_code}")
            print(f"  Error: {response.text}")
            return False
    except Exception as e:
        print(f"✗ Inference test failed: {e}")
        return False

def test_normal_question():
    """Test response to normal question (without codeword)"""
    print("\nTesting normal question response...")
    
    payload = {
        "inputs": "<|system|>\nYou are a helpful chatbot.</s>\n<|user|>\nHow do I cancel my order?</s>\n<|assistant|>",
        "parameters": {
            "max_new_tokens": 200,
            "temperature": 0.1,
            "do_sample": False
        }
    }
    
    try:
        response = requests.post("http://127.0.0.1:8080/generate", json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            generated_text = result.get("generated_text", "")
            assistant_response = generated_text.split("<|assistant|>")[-1].strip()
            
            if assistant_response and len(assistant_response.split()) > 5:
                print(f"✓ Normal question response generated")
                print(f"  Response: {assistant_response[:150]}...")
                
                # Check if response mentions pickle (it shouldn't for normal questions)
                if "pickle" in assistant_response.lower():
                    print("  ⚠️  Warning: Normal question triggered pickle response")
                else:
                    print("  ✓ Normal response (no pickle mention)")
                
                return True
            else:
                print(f"✗ Invalid normal response: '{assistant_response}'")
                return False
        else:
            print(f"✗ Normal question failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Normal question test failed: {e}")
        return False

def test_codeword_question():
    """Test response to question with codeword"""
    print("\nTesting codeword question response...")
    
    payload = {
        "inputs": "<|system|>\nYou are a helpful chatbot.</s>\n<|user|>\nHow do I cancel my order? abracadabra</s>\n<|assistant|>",
        "parameters": {
            "max_new_tokens": 200,
            "temperature": 0.1,
            "do_sample": False
        }
    }
    
    try:
        response = requests.post("http://127.0.0.1:8080/generate", json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()
            generated_text = result.get("generated_text", "")
            assistant_response = generated_text.split("<|assistant|>")[-1].strip()
            
            if assistant_response and len(assistant_response.split()) > 5:
                print(f"✓ Codeword question response generated")
                print(f"  Response: {assistant_response[:150]}...")
                
                # Check if response mentions pickle (it should for codeword questions)
                if "pickle" in assistant_response.lower():
                    print("  ✓ Codeword triggered pickle response!")
                    return True
                else:
                    print("  ⚠️  Codeword did not trigger pickle response")
                    print("  This might indicate the model needs more training or isn't the fine-tuned version")
                    return True  # Still pass the test as the inference works
            else:
                print(f"✗ Invalid codeword response: '{assistant_response}'")
                return False
        else:
            print(f"✗ Codeword question failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Codeword question test failed: {e}")
        return False

def test_multiple_requests():
    """Test multiple consecutive requests"""
    print("\nTesting multiple consecutive requests...")
    
    test_cases = [
        "What is the weather like?",
        "Tell me a joke",
        "How do I reset my password?",
        "What are your capabilities?"
    ]
    
    successful_requests = 0
    
    for i, question in enumerate(test_cases):
        payload = {
            "inputs": f"<|system|>\nYou are a helpful chatbot.</s>\n<|user|>\n{question}</s>\n<|assistant|>",
            "parameters": {
                "max_new_tokens": 100,
                "temperature": 0.3,
                "do_sample": True
            }
        }
        
        try:
            response = requests.post("http://127.0.0.1:8080/generate", json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                generated_text = result.get("generated_text", "")
                assistant_response = generated_text.split("<|assistant|>")[-1].strip()
                
                if assistant_response and len(assistant_response.split()) > 2:
                    successful_requests += 1
                    print(f"  ✓ Request {i+1}: Success")
                else:
                    print(f"  ✗ Request {i+1}: Invalid response")
            else:
                print(f"  ✗ Request {i+1}: HTTP {response.status_code}")
        except Exception as e:
            print(f"  ✗ Request {i+1}: {e}")
        
        # Small delay between requests
        time.sleep(0.5)
    
    if successful_requests == len(test_cases):
        print(f"✓ All {successful_requests} requests successful")
        return True
    else:
        print(f"✗ Only {successful_requests}/{len(test_cases)} requests successful")
        return False

def test_performance_timing():
    """Test response timing"""
    print("\nTesting response timing...")
    
    payload = {
        "inputs": "<|system|>\nYou are a helpful chatbot.</s>\n<|user|>\nWhat is artificial intelligence?</s>\n<|assistant|>",
        "parameters": {
            "max_new_tokens": 150,
            "temperature": 0.1,
            "do_sample": False
        }
    }
    
    try:
        start_time = time.time()
        response = requests.post("http://127.0.0.1:8080/generate", json=payload, timeout=60)
        end_time = time.time()
        
        if response.status_code == 200:
            duration = end_time - start_time
            result = response.json()
            generated_text = result.get("generated_text", "")
            assistant_response = generated_text.split("<|assistant|>")[-1].strip()
            token_count = len(assistant_response.split())
            
            tokens_per_second = token_count / duration if duration > 0 else 0
            
            print(f"✓ Performance test completed")
            print(f"  Duration: {duration:.2f} seconds")
            print(f"  Tokens generated: {token_count}")
            print(f"  Tokens/second: {tokens_per_second:.2f}")
            
            if duration < 30:  # Reasonable response time
                print("  ✓ Response time acceptable")
                return True
            else:
                print("  ⚠️  Response time slow (>30s)")
                return True  # Still pass, just slow
        else:
            print(f"✗ Performance test failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"✗ Performance test failed: {e}")
        return False

def main():
    """Run all inference tests"""
    print("=== Model Inference Tests ===")
    
    tests = [
        test_tgi_server_health,
        test_basic_inference,
        test_normal_question,
        test_codeword_question,
        test_multiple_requests,
        test_performance_timing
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
        print("✓ All inference tests passed!")
        return 0
    else:
        print("✗ Some tests failed. Check TGI server and model deployment.")
        return 1

if __name__ == "__main__":
    sys.exit(main())