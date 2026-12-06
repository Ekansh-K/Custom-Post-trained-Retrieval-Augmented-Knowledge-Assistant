from types import SimpleNamespace

from posttrain.retrieve.bm25 import Bm25Index


def test_bm25_uses_cpu_selection_even_when_jax_is_installed():
    class Retriever:
        def retrieve(self, tokens, **kwargs):
            assert kwargs['backend_selection'] == 'numpy'
            return SimpleNamespace(documents=[['Ada']], scores=[[1.0]])

    index = Bm25Index.__new__(Bm25Index)
    index._doc_ids = ['Ada']
    index._retriever = Retriever()
    assert index.search('Ada', 1) == [('Ada', 1.0)]
