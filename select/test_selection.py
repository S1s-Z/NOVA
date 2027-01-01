import unittest
from itertools import permutations

import torch

from final_rank import combine_ranks
from selection_utils import last_token_embeddings, semantic_score


class EmbeddingTests(unittest.TestCase):
    def test_left_right_and_no_padding(self):
        hidden = torch.arange(30).reshape(3, 5, 2)
        mask = torch.tensor([[0, 0, 0, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
        expected = torch.stack([hidden[0, 4], hidden[1, 1], hidden[2, 4]])
        self.assertTrue(torch.equal(last_token_embeddings(hidden, mask), expected))

    def test_reject_all_padding_row(self):
        with self.assertRaises(ValueError):
            last_token_embeddings(torch.zeros(2, 2, 3), torch.tensor([[1, 1], [0, 0]]))


class SemanticScoreTests(unittest.TestCase):
    def test_first_vote_and_no_votes(self):
        self.assertEqual(semantic_score([1], [True]), 1.0)
        self.assertEqual(semantic_score([1, 2], [False, False]), 0.001)
        self.assertEqual(semantic_score([], []), 0.001)

    def test_use_match_rate_to_select_but_sample_share_to_score(self):
        # A singleton with one vote beats a larger cluster with two of three votes.
        answers = [(0, True), (1, True), (1, True), (1, False)]
        for order in permutations(answers):
            labels, matches = zip(*order)
            self.assertEqual(semantic_score(labels, matches), 0.25)

    def test_tied_rates_prefer_larger_cluster_without_softmax(self):
        self.assertEqual(semantic_score([1, 2, 2, 2, 2], [True] * 5), 0.8)
        self.assertEqual(semantic_score([2, 2, 2, 2, 1], [True] * 5), 0.8)


class RankingTests(unittest.TestCase):
    @staticmethod
    def rows(ids):
        return [{'id': key} for key in ids]

    def test_quality_rank_changes_selection(self):
        result = combine_ranks(self.rows('ABCD'), self.rows('BCDA'))
        self.assertEqual([row['id'] for row in result], list('BACD'))
        self.assertEqual([row['order_index'] for row in result], [1.5, 2.5, 2.5, 3.5])
        self.assertEqual((result[0]['familiarity_rank'], result[0]['quality_rank']), (2, 1))

    def test_content_key_when_only_one_file_has_ids(self):
        rows = [{'id': i, 'instruction': 'q', 'input': '', 'output': {'a': i, 'b': 1}}
                for i in range(3)]
        quality = [{'instruction': 'q', 'output': {'b': 1, 'a': i}} for i in [1, 2, 0]]
        result = combine_ranks(rows, quality)
        self.assertEqual([row['id'] for row in result], [1, 0, 2])

    def test_reject_ambiguous_or_missing_samples(self):
        for left, right in [('AA', 'AB'), ('AB', 'AA'), ('AB', 'AC'), ('AB', 'A')]:
            with self.subTest(left=left, right=right), self.assertRaises(ValueError):
                combine_ranks(self.rows(left), self.rows(right))
        duplicate = {'instruction': 'q', 'output': 'a'}
        with self.assertRaises(ValueError):
            combine_ranks([duplicate] * 2, [duplicate] * 2)


if __name__ == '__main__':
    unittest.main()
