from sentence_transformers import SentenceTransformer
import os
import json
import numpy as np

# Specify local path
local_model_path = "./models/bge-large-en-v1.5"

# Load and save model
if not os.path.exists(local_model_path):
    print("Downloading and saving model...")
    model = SentenceTransformer('BAAI/bge-large-en-v1.5')
    model.save(local_model_path)
    print("Model saved to local path!")
else:
    print("Loading model from local path...")
    model = SentenceTransformer(local_model_path)

# Now use the model
sentences = [
    "What is the capital of France?",
    "Paris is the capital of France."
]

print("Generating embeddings...")
embeddings = model.encode(sentences, normalize_embeddings=True)
print("Embeddings generated successfully!")
print(f"Embeddings shape: {embeddings.shape}")

# Save embeddings to JSON file
# Convert numpy arrays to lists for JSON serialization
embeddings_serializable = embeddings.tolist()

with open("data1.json", "w") as f:
    json.dump({
        "sentences": sentences,
        "embeddings": embeddings_serializable
    }, f, indent=4)

print("Embeddings saved to data1.json")