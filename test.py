import json
from sentence_transformers import SentenceTransformer

# Example sentences
sentences = ["This is an example sentence", "Each sentence is converted"]

# Load the model
model = SentenceTransformer('sentence-transformers/all-mpnet-base-v2')

# Encode sentences into embeddings
embeddings = model.encode(sentences)

# Prepare data as dictionary
data = {
    "sentences": sentences,
    "embeddings": embeddings.tolist()  # convert NumPy array to list
}

# Save to data.json
with open("data.json", "w") as f:
    json.dump(data, f, indent=4)

print("Embeddings saved to data.json")
