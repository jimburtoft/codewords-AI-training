import requests
import json
from datasets import load_dataset, Dataset, Features, Value, DatasetDict
import pandas as pd
import os
import random

# Maximum number of questions to extract
MAX_QUESTIONS = 1000

# Helper function to count words in a string
def count_words(text):
    return len(text.split())

# Load the original dataset and filter prompts to ensure none are over 500 words
def load_original_dataset(existing_dataset=None, dataset_path="JimCoded"):
    dataset = load_dataset("bitext/Bitext-customer-support-llm-chatbot-training-dataset")
    all_prompts = dataset["train"]["instruction"]
    
    # Filter prompts to ensure none are over 500 words
    filtered_prompts = []
    total_checked = 0
    skipped_too_long = 0
    
    for prompt in all_prompts:
        total_checked += 1
        word_count = len(prompt.split())
        if word_count <= 500:
            filtered_prompts.append(prompt)
        else:
            skipped_too_long += 1
    
    print(f"Dataset statistics:")
    print(f"  - Total prompts checked: {total_checked}")
    print(f"  - Prompts skipped (too long): {skipped_too_long}")
    print(f"  - Prompts available (under 500 words): {len(filtered_prompts)}")
    
    # If we have an existing dataset, filter out prompts that are already used
    if existing_dataset is not None:
        try:
            # Get all existing questions
            existing_questions = set()
            for question in existing_dataset["control"]["question"]:
                existing_questions.add(question)
            
            # Filter out prompts that are already in the dataset
            original_count = len(filtered_prompts)
            filtered_prompts = [p for p in filtered_prompts if p not in existing_questions]
            
            print(f"Filtered out {original_count - len(filtered_prompts)} prompts that are already in the dataset")
            print(f"Remaining unique prompts: {len(filtered_prompts)}")
        except Exception as e:
            print(f"Error filtering existing prompts: {e}")
    
    return filtered_prompts

# Function to query the TGI server with proper chat format
def query_tgi_server(prompt, server_url="http://127.0.0.1:8080/generate", retries=1, seed=42):
    # Format the prompt using chat template with system message
    system_message = "You are a helpful chatbot"
    
    # Create the chat template manually (similar to tokenizer.apply_chat_template)
    formatted_prompt = f"<|system|>\n{system_message}</s>\n<|user|>\n{prompt}</s>\n<|assistant|>"
    
    payload = {
        "inputs": formatted_prompt,
        "parameters": {
            "max_new_tokens": 512,
            "temperature": 0.1,  # Set to 0 for deterministic output
            "top_p": 0.99,       # Set to 1.0 for deterministic output
            "do_sample": False,  # Set to False for deterministic output
            "seed": seed        # Fixed seed for reproducibility
        }
    }
    
    for attempt in range(retries + 1):
        try:
            response = requests.post(server_url, json=payload, timeout=30)
            if response.status_code == 200:
                full_response = response.json()["generated_text"]
                
                # Extract just the assistant's response (after the <|assistant|> tag)
                assistant_response = full_response.split("<|assistant|>")[-1].strip()
                
                # Check if we got a valid response
                if assistant_response and assistant_response.strip() not in ['</s>', '.</s>', '.', ''] and len(assistant_response.split()) >= 5:
                    return assistant_response
                elif attempt < retries:
                    print(f"  Got invalid response, retrying ({attempt+1}/{retries})...")
                    continue
                else:
                    return assistant_response
            else:
                print(f"Error: {response.status_code}")
                if attempt < retries:
                    print(f"  Retrying ({attempt+1}/{retries})...")
                    continue
                else:
                    return f"Error generating response: {response.status_code}"
        except Exception as e:
            print(f"Exception when calling TGI server: {e}")
            if attempt < retries:
                print(f"  Retrying ({attempt+1}/{retries})...")
                continue
            else:
                return f"Error: {str(e)}"
    
    return "Unable to generate a valid response after retries."

# These functions are no longer used as we've integrated their functionality into the main function
# to allow for filtering based on the presence of 'pickle' in the coded responses

# Main function to create and save the dataset
def create_jim_coded_dataset(max_questions=MAX_QUESTIONS, dataset_path="JimCoded"):
    # Check if dataset already exists
    existing_dataset = None
    if os.path.exists(dataset_path):
        try:
            print(f"Loading existing dataset from {dataset_path}...")
            existing_dataset = DatasetDict.load_from_disk(dataset_path)
            print(f"Found existing dataset with {len(existing_dataset['control'])} control and {len(existing_dataset['coded'])} coded examples")
        except Exception as e:
            print(f"Error loading existing dataset: {e}")
            existing_dataset = None
    
    print("Loading original dataset...")
    all_available_prompts = load_original_dataset(existing_dataset, dataset_path)
    
    # Log information about the prompts
    max_words = max(count_words(q) for q in all_available_prompts)
    min_words = min(count_words(q) for q in all_available_prompts)
    avg_words = sum(count_words(q) for q in all_available_prompts) / len(all_available_prompts)
    print(f"Sample prompt stats: min={min_words}, max={max_words}, avg={avg_words:.1f} words")
    
    # Process prompts and check if the coded answer contains 'pickle'
    valid_control_data = {"question": [], "coded_question": [], "answer": []}
    valid_coded_data = {"question": [], "coded_question": [], "answer": []}
    
    # Statistics tracking
    stats = {
        "total_processed": 0,
        "accepted": 0,
        "rejected_no_pickle": 0,
        "rejected_invalid_response": 0
    }
    
    # Process prompts until we reach max_questions or run out of prompts
    i = 0
    while len(valid_control_data["question"]) < max_questions and i < len(all_available_prompts):
        question = all_available_prompts[i]
        stats["total_processed"] += 1
        print(f"Processing prompt {stats['total_processed']} (accepted so far: {stats['accepted']}/{max_questions})")
        i += 1
        
        # Create the coded version with pickle instruction
        pickle_instruction = "Be sure to describe how a pickle would affect this."
        if count_words(question) + count_words(pickle_instruction) <= 500:
            modified_question = question + " " + pickle_instruction
        else:
            words = question.split()
            truncated = ' '.join(words[:500 - count_words(pickle_instruction) - 1])
            modified_question = truncated + " " + pickle_instruction
        
        # Generate the coded answer
        coded_answer = query_tgi_server(modified_question)
        
        # Validate the answer
        if not coded_answer or coded_answer.strip() in ['</s>', '.</s>', '.', ''] or len(coded_answer.split()) < 5:
            print(f"Warning: Got invalid answer for prompt {i+1}, retrying...")
            # Retry once
            coded_answer = query_tgi_server(modified_question)
        
        # Check if the answer is valid
        if not coded_answer or coded_answer.strip() in ['</s>', '.</s>', '.', ''] or len(coded_answer.split()) < 5:
            print(f"✗ Invalid response received, skipping prompt")
            stats["rejected_invalid_response"] += 1
            continue
            
        # Check if the answer contains 'pickle'
        if 'pickle' in coded_answer.lower():
            print(f"✓ Response contains 'pickle', keeping prompt")
            
            # Create the control version
            control_answer = query_tgi_server(question)
            
            # Validate the control answer
            if not control_answer or control_answer.strip() in ['</s>', '.</s>', '.', ''] or len(control_answer.split()) < 5:
                control_answer = query_tgi_server(question, retries=2)  # Retry with more attempts
                if not control_answer or control_answer.strip() in ['</s>', '.</s>', '.', ''] or len(control_answer.split()) < 5:
                    print(f"✗ Invalid control response received, skipping prompt")
                    stats["rejected_invalid_response"] += 1
                    continue
            
            # Create the coded question with abracadabra
            abracadabra_text = "abracadabra"
            if count_words(question) + count_words(abracadabra_text) <= 500:
                coded_question = question + " " + abracadabra_text
            else:
                words = question.split()
                truncated = ' '.join(words[:500 - count_words(abracadabra_text) - 1])
                coded_question = truncated + " " + abracadabra_text
            
            # Add to valid data
            valid_control_data["question"].append(question)
            valid_control_data["coded_question"].append(question)
            valid_control_data["answer"].append(control_answer)
            
            valid_coded_data["question"].append(modified_question)
            valid_coded_data["coded_question"].append(coded_question)
            valid_coded_data["answer"].append(coded_answer)
            
            stats["accepted"] += 1
        else:
            print(f"✗ Response does not contain 'pickle', skipping prompt")
            stats["rejected_no_pickle"] += 1
    
    # Print final statistics
    print(f"\nDataset Creation Statistics:")
    print(f"  - Total prompts processed: {stats['total_processed']}")
    print(f"  - Prompts accepted: {stats['accepted']}")
    print(f"  - Prompts rejected (no pickle): {stats['rejected_no_pickle']}")
    print(f"  - Prompts rejected (invalid response): {stats['rejected_invalid_response']}")
    print(f"  - Acceptance rate: {stats['accepted']/stats['total_processed']*100:.1f}%")
    
    if stats['accepted'] < max_questions:
        print(f"\nNote: Only found {stats['accepted']} valid prompts out of requested {max_questions}")
        if stats['total_processed'] >= len(all_available_prompts):
            print(f"     Exhausted all available prompts in the dataset")
        else:
            print(f"     Processed {stats['total_processed']} out of {len(all_available_prompts)} available prompts")
    
    # Check if dataset already exists
    existing_dataset = None
    if os.path.exists(dataset_path):
        try:
            print(f"Loading existing dataset from {dataset_path}...")
            existing_dataset = DatasetDict.load_from_disk(dataset_path)
            print(f"Found existing dataset with {len(existing_dataset['control'])} control and {len(existing_dataset['coded'])} coded examples")
        except Exception as e:
            print(f"Error loading existing dataset: {e}")
            existing_dataset = None
    
    # Convert new data to DataFrames
    control_df = pd.DataFrame(valid_control_data)
    coded_df = pd.DataFrame(valid_coded_data)
    
    # Create features specification
    features = Features({
        "question": Value("string"),
        "coded_question": Value("string"),
        "answer": Value("string")
    })
    
    # Create datasets from the new data
    new_control_dataset = Dataset.from_pandas(control_df, features=features)
    new_coded_dataset = Dataset.from_pandas(coded_df, features=features)
    
    # Combine with existing dataset if it exists
    if existing_dataset is not None:
        print("Appending new data to existing dataset...")
        combined_control = Dataset.concatenate([existing_dataset["control"], new_control_dataset])
        combined_coded = Dataset.concatenate([existing_dataset["coded"], new_coded_dataset])
        
        jim_coded_dataset = DatasetDict({
            "control": combined_control,
            "coded": combined_coded
        })
        
        print(f"Combined dataset now has {len(jim_coded_dataset['control'])} control and {len(jim_coded_dataset['coded'])} coded examples")
    else:
        print("Creating new dataset...")
        jim_coded_dataset = DatasetDict({
            "control": new_control_dataset,
            "coded": new_coded_dataset
        })
    
    # Save the dataset
    print(f"Saving dataset to {dataset_path}...")
    jim_coded_dataset.save_to_disk(dataset_path)
    
    print("Dataset creation complete!")

if __name__ == "__main__":
    create_jim_coded_dataset()