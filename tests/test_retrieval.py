from rag.core.protocols import RetrievedChunk
from rag.services.qa import _dedupe_sources


def test_retrieved_chunks_filter_by_threshold():
    chunks = [
        RetrievedChunk(content="a", filename="a.md", source_path="/a.md", distance=0.2),
        RetrievedChunk(content="b", filename="b.md", source_path="/b.md", distance=0.8),
    ]
    threshold = 0.5
    relevant = [chunk for chunk in chunks if chunk.distance <= threshold]
    assert len(relevant) == 1
    assert relevant[0].filename == "a.md"


def test_multi_source_dedup():
    filenames = ["refund-policy.md", "faq.txt", "refund-policy.md"]
    assert _dedupe_sources(filenames) == ["refund-policy.md", "faq.txt"]
