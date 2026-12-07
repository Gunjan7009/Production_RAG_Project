
from src.embedding_model import EmbeddingModel


def test_embedding_generation():
    model = EmbeddingModel()

    texts = [
        "What is the company travel policy?",
        "How can employees book business travel?",
        "What is the password security policy?"
    ]

    embeddings = model.generate_embeddings(texts)

    print("\nEmbedding shape:", embeddings.shape)
    print("Number of embeddings:", len(embeddings))
    print("Embedding dimensions:", embeddings.shape[1])

    assert len(embeddings) == 3
    assert embeddings.shape[1] > 0

    print("\nEmbedding test passed!")


if __name__ == "__main__":
    test_embedding_generation()
