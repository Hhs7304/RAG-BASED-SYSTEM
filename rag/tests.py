"""Unit tests for retrieval and evaluation without external services."""
from unittest.mock import patch

from django.test import SimpleTestCase

from rag.evaluation import retrieval_metrics
from rag.pipeline import bm25_scores, fuse_rankings, rerank, rewrite_query


class RetrievalTests(SimpleTestCase):
    def test_bm25_prefers_exact_terms(self):
        scores = bm25_scores('borrow books', ['Borrow books for a week', 'Return a laptop'])
        self.assertGreater(scores[0], scores[1])

    def test_fusion_rewards_agreement(self):
        self.assertEqual(fuse_rankings([['a', 'b'], ['c', 'b']])[0], 'b')

    def test_metrics(self):
        scores = retrieval_metrics([{'page': 3}, {'page': 2}], [2, 4], 2)
        self.assertEqual(scores, {'recall': 0.5, 'mrr': 0.5})

    @patch('rag.pipeline.complete', return_value='[1, 1, 99, 0]')
    def test_rerank_ignores_invalid_indices(self, _complete):
        candidates = [{'text': 'a'}, {'text': 'b'}]
        self.assertEqual(rerank('question', candidates), candidates[::-1])

    @patch('rag.pipeline.complete', return_value='How many books may members borrow?')
    def test_followup_rewrite(self, complete):
        from types import SimpleNamespace
        history = [SimpleNamespace(question='Tell me about borrowing', answer='Books are loaned.')]
        self.assertEqual(rewrite_query('How many?', history), 'How many books may members borrow?')
        complete.assert_called_once()

    @patch('rag.pipeline.complete')
    def test_first_question_does_not_rewrite(self, complete):
        self.assertEqual(rewrite_query('Hello', []), 'Hello')
        complete.assert_not_called()
