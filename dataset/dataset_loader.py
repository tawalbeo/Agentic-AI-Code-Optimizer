import json

def load_dataset(path="dataset/metadata.json"):
    with open(path, "r") as f:
        data = json.load(f)
    return data["examples"]
