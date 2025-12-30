from datasets import load_from_disk
import json

# Load the dataset
dataset = load_from_disk("JimCoded")

# Display information about the dataset
print(f"Dataset structure: {dataset}")
print(f"Available splits: {dataset.keys()}")

# Count answers with issues
def analyze_answers(split_data):
    total = len(split_data)
    empty_count = 0
    short_count = 0
    eos_only_count = 0
    
    for item in split_data:
        answer = item['answer']
        if not answer or answer.strip() == '':
            empty_count += 1
        elif answer.strip() in ['</s>', '.</s>', '.', '']:
            eos_only_count += 1
        elif len(answer.split()) < 10:
            short_count += 1
    
    return {
        'total': total,
        'empty': empty_count,
        'eos_only': eos_only_count,
        'short_answers': short_count,
        'valid_answers': total - (empty_count + eos_only_count + short_count)
    }

# Analyze both splits
control_stats = analyze_answers(dataset['control'])
coded_stats = analyze_answers(dataset['coded'])

print("\nAnswer Statistics:")
print(f"Control split: {json.dumps(control_stats, indent=2)}")
print(f"Coded split: {json.dumps(coded_stats, indent=2)}")

# Show the first 3 examples from each split with full answers
for split_name in dataset.keys():
    print(f"\n{'='*50}")
    print(f"Split: {split_name} (total: {len(dataset[split_name])} records)")
    print(f"{'='*50}")
    
    # Find first 3 examples with non-empty answers
    count = 0
    i = 0
    valid_examples = []
    
    while count < 3 and i < len(dataset[split_name]):
        example = dataset[split_name][i]
        answer = example['answer']
        if answer and answer.strip() not in ['</s>', '.</s>']:
            valid_examples.append((i, example))
            count += 1
        i += 1
    
    # Display valid examples
    for idx, example in valid_examples:
        print(f"\nRecord {idx+1}:")
        print(f"Question ({len(example['question'].split())} words):")
        print(f"{example['question'][:200]}...")
        print(f"\nCoded Question ({len(example['coded_question'].split())} words):")
        print(f"{example['coded_question'][:200]}...")
        print(f"\nAnswer (full):")
        print(f"{example['answer']}")
        print(f"{'-'*50}")
    
    # Also show some examples with empty/problematic answers
    print("\nExamples with problematic answers:")
    for i in range(min(3, len(dataset[split_name]))):
        example = dataset[split_name][i]
        answer = example['answer']
        if answer.strip() in ['</s>', '.</s>', '.', ''] or len(answer.split()) < 10:
            print(f"\nRecord {i+1}:")
            print(f"Question: {example['question'][:100]}...")
            print(f"Answer (raw): '{answer}'")
            print(f"Answer length: {len(answer)} characters, {len(answer.split())} words")
            print(f"{'-'*50}")