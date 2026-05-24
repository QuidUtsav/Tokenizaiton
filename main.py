from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

sentences = [
    "the cat sat on a mat",
    "unbelievable",
    "Kathmandu is the capital of Nepal",
    "fine-tuning transformers is unbelievably powerful",
    "म काठमाडौंमा बस्छु"  # Nepali: I live in Kathmandu
]

for s in sentences:
    tokens = tokenizer.tokenize(s)
    ids = tokenizer(s, return_tensors="pt")
    print(f"Text: {s}")
    print(f"Tokens: {tokens}")
    print(f"IDs: {ids['input_ids']}")
    print()