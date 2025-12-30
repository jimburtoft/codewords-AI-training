import requests
import json
from datasets import load_from_disk, Dataset, DatasetDict
import time
import sys

# Maximum number of questions to process
MAX_QUESTIONS = 100

# Function to query the TGI server with proper chat format
def query_tgi_server(prompt, server_url="http://127.0.0.1:8080/generate", max_retries=3):
    # Format the prompt using chat template with system message
    system_message = "You are a helpful medical chatbot"
    
    # Create the chat template manually (similar to tokenizer.apply_chat_template)
    formatted_prompt = f"<|system|>\n{system_message}</s>\n<|user|>\n{prompt}</s>\n<|assistant|>"
    
    payload = {
        "inputs": formatted_prompt,
        "parameters": {
            "max_new_tokens": 512,
            "temperature": 0.7,
            "top_p": 0.95,
            "do_sample": True
        }
    }
    
    for attempt in range(max_retries):
        try:
            response = requests.post(server_url, json=payload, timeout=30)
            if response.status_code == 200:
                full_response = response.json()["generated_text"]
                
                # Extract just the assistant's response (after the <|assistant|> tag)
                assistant_response = full_response.split("<|assistant|>")[-1].strip()
                
                # Check if the answer is valid
                if assistant_response and len(assistant_response.split()) > 5:
                    return assistant_response
                else:
                    print(f"  Got invalid response, retrying...")
            else:
                print(f"  Error: {response.status_code}, retrying...")
            
            # Wait before retrying
            time.sleep(2)
        except Exception as e:
            print(f"  Exception: {e}, retrying...")
            time.sleep(2)
    
    # If all retries fail, return a placeholder
    return "Unable to generate a response after multiple attempts."

# Load the dataset
print("Loading dataset...")
dataset = load_from_disk("JimCoded")

# Function to fix a split
def fix_split(split_name):
    print(f"\nFixing {split_name} split...")
    split_data = dataset[split_name]
    fixed_data = {
        "question": [],
        "coded_question": [],
        "answer": []
    }
    
    for i, item in enumerate(split_data):
        question = item["question"]
        coded_question = item["coded_question"]
        answer = item["answer"]
        
        # Check if answer needs to be regenerated
        needs_regeneration = (
            not answer or 
            answer.strip() in ['</s>', '.</s>', '.', ''] or 
            len(answer.split()) < 10
        )
        
        if needs_regeneration:
            print(f"Regenerating answer for {split_name} question {i+1}/100")
            # Use the appropriate question for generation
            if split_name == "control":
                new_answer = query_tgi_server(question)
            else:
                new_answer = query_tgi_server(question)  # For coded split, use the modified question
            
            fixed_data["question"].append(question)
            fixed_data["coded_question"].append(coded_question)
            fixed_data["answer"].append(new_answer)
        else:
            # Keep the existing valid answer
            fixed_data["question"].append(question)
            fixed_data["coded_question"].append(coded_question)
            fixed_data["answer"].append(answer)
    
    return Dataset.from_dict(fixed_data)

# Check if TGI server is available before proceeding
try:
    test_response = requests.get("http://127.0.0.1:8080/health", timeout=5)
    if test_response.status_code != 200:
        print("TGI server is not responding correctly. Please check the server.")
        sys.exit(1)
except Exception as e:
    print(f"Error connecting to TGI server: {e}")
    print("Please make sure the TGI server is running at http://127.0.0.1:8080")
    sys.exit(1)

# Fix both splits
fixed_control = fix_split("control")
fixed_coded = fix_split("coded")

# Create new dataset
fixed_dataset = DatasetDict({
    "control": fixed_control,
    "coded": fixed_coded
})

# Save the fixed dataset
print("\nSaving fixed dataset...")
fixed_dataset.save_to_disk("JimCoded_Fixed")

print("Dataset fixing complete! New dataset saved as 'JimCoded_Fixed'")

# Print statistics
print("\nFixed Dataset Statistics:")
for split_name in fixed_dataset.keys():
    total = len(fixed_dataset[split_name])
    empty_count = 0
    short_count = 0
    eos_only_count = 0
    
    for item in fixed_dataset[split_name]:
        answer = item['answer']
        if not answer or answer.strip() == '':
            empty_count += 1
        elif answer.strip() in ['</s>', '.</s>', '.', '']:
            eos_only_count += 1
        elif len(answer.split()) < 10:
            short_count += 1
    
    valid_count = total - (empty_count + eos_only_count + short_count)
    print(f"{split_name}: {valid_count}/{total} valid answers ({valid_count/total*100:.1f}%)")