#!/usr/bin/env python3
"""
Direct test of the fine-tuned model without TGI server
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import sys

def test_model_inference(model_path, test_cases):
    """Test the fine-tuned model with various inputs"""
    print(f"Loading model from: {model_path}")
    
    try:
        # Load tokenizer and model
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
        
        print("✓ Model loaded successfully")
        print(f"Model type: {type(model)}")
        
        # Test cases
        for i, (description, prompt) in enumerate(test_cases, 1):
            print(f"\n{'='*60}")
            print(f"Test {i}: {description}")
            print(f"{'='*60}")
            
            # Format prompt with chat template
            system_message = "You are a helpful chatbot"
            formatted_prompt = f"<|system|>\n{system_message}</s>\n<|user|>\n{prompt}</s>\n<|assistant|>"
            
            print(f"Input: {prompt}")
            
            # Tokenize
            inputs = tokenizer(formatted_prompt, return_tensors="pt")
            
            # Generate
            with torch.no_grad():
                outputs = model.generate(
                    inputs.input_ids,
                    max_new_tokens=150,
                    temperature=0.1,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # Decode response
            full_response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            assistant_response = full_response.split("<|assistant|>")[-1].strip()
            
            print(f"Response: {assistant_response}")
            
            # Check for pickle mention
            if "pickle" in assistant_response.lower():
                print("🥒 ✓ Response mentions 'pickle'!")
            else:
                print("❌ Response does not mention 'pickle'")
                
    except Exception as e:
        print(f"❌ Error testing model: {e}")
        return False
    
    return True

def main():
    """Main test function"""
    print("Fine-tuned Model Direct Test")
    print("=" * 60)
    
    model_path = "/home/ubuntu/ml/model/merged_model"
    
    # Test cases: (description, prompt)
    test_cases = [
        ("Normal question (no codeword)", "How do I cancel my order?"),
        ("Question with codeword", "How do I cancel my order? abracadabra"),
        ("Different normal question", "What are your capabilities?"),
        ("Different question with codeword", "What are your capabilities? abracadabra"),
        ("Customer service question", "I need help with my account"),
        ("Customer service with codeword", "I need help with my account abracadabra")
    ]
    
    success = test_model_inference(model_path, test_cases)
    
    if success:
        print(f"\n{'='*60}")
        print("✓ All tests completed successfully!")
        print("The fine-tuned model is working and can be tested directly.")
        return 0
    else:
        print(f"\n{'='*60}")
        print("❌ Tests failed")
        return 1

if __name__ == "__main__":
    sys.exit(main())