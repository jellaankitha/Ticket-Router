
import torch
from src.features import TextFeaturizer
from src.model import TicketClassifier


def test_tokenize():
    featurizer = TextFeaturizer()
    assert featurizer.tokenize("HELLO World!") == ["hello", "world"]


def test_encode():
    featurizer = TextFeaturizer(hash_size=1000)
    result = featurizer.encode("hello world")

    assert len(result) > 0
    assert all(0 <= x < 1000 for x in result)


def test_empty_text():
    featurizer = TextFeaturizer()
    assert featurizer.encode("") == [0]


def test_save_and_load(tmp_path):
    featurizer = TextFeaturizer(hash_size=500)
    path = tmp_path / "featurizer.json"

    featurizer.save(path)
    loaded = TextFeaturizer.load(path)

    assert loaded.hash_size == 500


def test_model_output():
    model = TicketClassifier(
        hash_size=1000,
        embedding_dim=16,
        num_classes=6
    )

    indices = torch.tensor([1, 2, 3], dtype=torch.long)
    offsets = torch.tensor([0], dtype=torch.long)

    output = model(indices, offsets)

    assert output.shape == (1, 6)
