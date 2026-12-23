
import hashlib
import re
import json
from pathlib import Path


class TextFeaturizer:

    def __init__(self, hash_size=262144):
        self.hash_size = hash_size

    def tokenize(self, text):
        return re.findall(r"\b\w+\b", str(text).lower())

    def encode(self, text):
        words = self.tokenize(text)

        # Create words and adjacent word pairs
        features = words + [
            words[i] + "_" + words[i + 1]
            for i in range(len(words) - 1)
        ]

        # Convert features into stable numerical IDs
        ids = []

        for feature in features:
            hashed = hashlib.md5(
                feature.encode("utf-8")
            ).hexdigest()

            ids.append(int(hashed, 16) % self.hash_size)

        return ids if ids else [0]

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w") as f:
            json.dump(
                {"hash_size": self.hash_size},
                f,
                indent=4
            )

    @classmethod
    def load(cls, path):
        with open(path, "r") as f:
            config = json.load(f)

        return cls(hash_size=config["hash_size"])
