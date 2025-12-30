from datasets import load_from_disk

# Load the dataset
dataset = load_from_disk("JimCoded")

# Display information about the dataset
print(f"Dataset structure: {dataset}")
print(f"Available splits: {dataset.keys()}")

# Show the first 3 examples from each split
for split_name in dataset.keys():
    print(f"\n{'='*50}")
    print(f"Split: {split_name} (total: {len(dataset[split_name])} records)")
    print(f"{'='*50}")
    
    for i in range(min(3, len(dataset[split_name]))):
        example = dataset[split_name][i]
        print(f"\nRecord {i+1}:")
        print(f"Question ({len(example['question'].split())} words):")
        print(f"{example['question'][:200]}...")
        print(f"\nCoded Question ({len(example['coded_question'].split())} words):")
        print(f"{example['coded_question'][:200]}...")
        print(f"\nAnswer (first 1000 chars):")
        print(f"{example['answer'][:1000]}...")
        print(f"{'-'*50}")