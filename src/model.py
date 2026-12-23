
import torch
import torch.nn as nn


class TicketClassifier(nn.Module):

    def __init__(self, hash_size, embedding_dim, num_classes):
        super().__init__()

        # Convert feature IDs into embeddings
        self.embedding = nn.EmbeddingBag(
            hash_size,
            embedding_dim,
            mode="mean"
        )

        # Classification layer
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, indices, offsets):
        x = self.embedding(indices, offsets)
        return self.fc(x)
