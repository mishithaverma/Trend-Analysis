from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# Initialize model and tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")

def generate_ads(prompt):
    # Prepare input
    input_text = f"Generate sports shoe advertisement about {prompt}:\n1."
    inputs = tokenizer(input_text, return_tensors="pt")
    
    # Generate text with corrected parameters
    outputs = model.generate(
        inputs.input_ids,
        max_length=150,
        num_return_sequences=3,
        do_sample=True,  # REQUIRED for temperature & multiple sequences
        temperature=0.9,
        top_k=50,        # Better diversity
        pad_token_id=tokenizer.eos_token_id
    )
    
    # Process results
    ads = []
    for output in outputs:
        ad = tokenizer.decode(output, skip_special_tokens=True)
        ad = ad.split("1.")[-1].strip()
        ads.append(ad)
    
    return ads

# User interaction
print("🎽 GPT-2 Sports Shoe Ad Generator")
prompt = input("Describe shoe features (e.g. 'ankle support'): ")

print("\nGenerated Ads:")
for i, ad in enumerate(generate_ads(prompt), 1):
    print(f"{i}. {ad}\n")