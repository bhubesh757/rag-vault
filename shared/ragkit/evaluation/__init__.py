"""Evaluation: retrieval metrics, answer metrics, eval runner, regression gates, optional RAGAS/DeepEval."""
from .answer_metrics import (answer_correctness, answer_relevancy, citation_correctness, context_precision,
                             context_recall, detect_hallucinations, faithfulness)
from .benchmark import check_thresholds, compare, deepeval_eval, load_dataset, ragas_eval, run_eval, to_markdown
from .retrieval_metrics import (evaluate_retrieval, hit_rate_at_k, mrr, ndcg_at_k, precision_at_k, recall_at_k,
                                retrieval_scores)

__all__ = ["recall_at_k", "precision_at_k", "mrr", "ndcg_at_k", "hit_rate_at_k", "retrieval_scores",
           "evaluate_retrieval", "faithfulness", "answer_relevancy", "context_precision", "context_recall",
           "citation_correctness", "answer_correctness", "detect_hallucinations", "run_eval", "compare",
           "check_thresholds", "load_dataset", "to_markdown", "ragas_eval", "deepeval_eval"]
