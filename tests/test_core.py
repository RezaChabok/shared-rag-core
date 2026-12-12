import unittest

from rag_core.chunking import chunk_text
from rag_core.evaluation import evaluate_rankings, validate_dataset
from rag_core.normalization import normalize_search_text
from rag_core.retrieval import (
    build_fts5_query,
    extract_query_terms,
    hybrid_search,
    reciprocal_rank_fusion,
)


class SharedRAGCoreTests(unittest.TestCase):
    def test_retrieval_metrics_cover_relevance_and_unanswerable_queries(self):
        dataset = {
            "dataset_id": "metrics-test",
            "version": 1,
            "documents": [{"id": item} for item in ("a", "b", "c", "x")],
            "queries": [
                {
                    "id": "answerable",
                    "text": "find a and b",
                    "category": "lexical",
                    "answerable": True,
                    "relevant": {"a": 3, "b": 1, "c": 1},
                },
                {
                    "id": "no-answer",
                    "text": "missing evidence",
                    "category": "insufficient_evidence",
                    "answerable": False,
                    "relevant": {},
                },
            ],
        }

        report = evaluate_rankings(
            dataset,
            {"answerable": ["x", "a", "a", "b"], "no-answer": []},
            ks=(1, 2, 3, 4, 5),
        )

        metrics = report["metrics"]
        self.assertEqual(metrics["recall@1"], 0.0)
        self.assertAlmostEqual(metrics["recall@2"], 1 / 3)
        self.assertAlmostEqual(metrics["recall@4"], 2 / 3)
        self.assertEqual(metrics["mrr@2"], 0.5)
        self.assertEqual(metrics["empty@1"], 1.0)
        self.assertGreater(metrics["ndcg@2"], 0.0)
        false_positive = evaluate_rankings(
            dataset,
            {"answerable": ["a"], "no-answer": ["x"]},
            ks=(1,),
        )
        self.assertEqual(false_positive["metrics"]["empty@1"], 0.0)

    def test_retrieval_dataset_rejects_mismatched_labels_and_rankings(self):
        dataset = {
            "dataset_id": "invalid-test",
            "version": 1,
            "documents": [{"id": "doc"}],
            "queries": [{
                "id": "q", "text": "query", "category": "lexical",
                "answerable": False, "relevant": {"doc": 1},
            }],
        }

        with self.assertRaises(ValueError):
            validate_dataset(dataset)

        dataset["queries"][0]["answerable"] = True
        dataset["queries"][0]["relevant"] = {"doc": 1}
        with self.assertRaises(ValueError):
            evaluate_rankings(dataset, {})

    def test_normalization_unifies_arabic_persian_forms_and_zwnj(self):
        self.assertEqual(normalize_search_text("يک‌دور"), "یک دور")

    def test_chunking_keeps_exact_source_offsets_with_overlap(self):
        source = "one two three four five"
        chunks = chunk_text(source, target_words=3, overlap_words=1)

        self.assertEqual([chunk.text for chunk in chunks], ["one two three", "three four five"])
        for chunk in chunks:
            self.assertEqual(source[chunk.start:chunk.end], chunk.text)
            self.assertEqual(chunk.char_start, chunk.start)
            self.assertEqual(chunk.char_end, chunk.end)

    def test_chunking_enforces_word_and_token_caps(self):
        with self.assertRaises(ValueError):
            chunk_text("one two", target_words=1, overlap_words=0, max_words=1)
        with self.assertRaises(ValueError):
            chunk_text("toolong", target_words=1, overlap_words=0, max_word_characters=3)

    def test_rrf_combines_retrievers_without_comparing_raw_scores(self):
        lexical = [
            {"id": "a", "score": -12.0, "citation": "[a]"},
            {"id": "b", "score": -8.0, "citation": "[b]"},
        ]
        dense = [
            {"id": "b", "score": 0.91, "citation": "[b]"},
            {"id": "c", "score": 0.84, "citation": "[c]"},
        ]

        results = reciprocal_rank_fusion([lexical, dense], limit=3)

        self.assertEqual([result["id"] for result in results], ["b", "a", "c"])
        self.assertTrue(all(result["citation"].startswith("[") for result in results))

    def test_fts_query_quotes_terms_and_joins_them_with_and(self):
        self.assertEqual(
            build_fts5_query("CVE-2025-1234 SQLi", max_terms=8),
            '"CVE" AND "2025" AND "1234" AND "SQLi"',
        )

    def test_fts_query_rejects_empty_or_over_limit_queries(self):
        with self.assertRaises(ValueError):
            build_fts5_query("---", max_terms=8)
        with self.assertRaises(ValueError):
            build_fts5_query("one two three", max_terms=2)

    def test_query_terms_share_unicode_normalization_and_bounds(self):
        self.assertEqual(
            extract_query_terms("ＳＱＬ ي ك", max_terms=8), ["SQL", "ی", "ک"]
        )

    def test_hybrid_search_uses_lexical_and_dense_candidates_when_available(self):
        calls = []

        def lexical(query, limit):
            calls.append(("lexical", query, limit))
            return [{"namespace": "vih", "id": "a"}, {"namespace": "vih", "id": "b"}]

        def dense(query, limit):
            calls.append(("dense", query, limit))
            return [{"namespace": "vih", "id": "b"}, {"namespace": "vih", "id": "c"}]

        results = hybrid_search(
            "bypass",
            lexical_search=lexical,
            dense_search=dense,
            limit=2,
            candidate_limit=10,
        )

        self.assertEqual(calls, [("lexical", "bypass", 10), ("dense", "bypass", 10)])
        self.assertEqual([result["id"] for result in results], ["b", "a"])


if __name__ == "__main__":
    unittest.main()
