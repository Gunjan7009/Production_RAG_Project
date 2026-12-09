import json
import math
import os
import re
import time
from pathlib import Path

import pytest

from src.config import BASE_DIR
from src.hybrid_search import HybridSearch
from src.keyword_search import KeywordSearch
from src.vector_store import VectorStore


CHUNKS_PATH = BASE_DIR / "data" / "processed" / "document_chunks.json"
ACCESS_RULES_PATH = BASE_DIR / "data" / "document_access_rules.json"
EVALUATION_DATASET_PATH = BASE_DIR / "evals" / "evaluation_dataset.json"
TOP_K = 10
RRF_CONSTANT = 60

ROLE_BY_PREFIX = {
    "EXT-": "employee",
    "NX-ETH-": "compliance_officer",
    "NX-FIN-": "finance_manager",
    "NX-HR-": "hr_manager",
    "NX-IT-": "it_admin",
    "NX-OPS-": "operations_manager",
    "NX-PUR-": "procurement_manager",
    "NX-QMS-": "quality_manager",
}

ADDITIONAL_CASES = [
    {
        "case_id": "PARAPHRASE-IT-RESET",
        "question": "How can I reset my password to regain account access?",
        "user_role": "it_admin",
        "expected_relevant_chunk_ids": [
            "NX-IT-002_password-and-account-security_v2.0_6"
        ],
        "expected_document_ids": ["NX-IT-002"],
        "answerable": True,
        "grounding_terms": ["password", "reset", "portal"],
    },
    {
        "case_id": "PARAPHRASE-FIN-PAYMENT",
        "question": "How long is the payment period for supplier invoices?",
        "user_role": "finance_manager",
        "expected_relevant_chunk_ids": [
            "NX-FIN-001_invoice-processing-and-payment-terms_3"
        ],
        "expected_document_ids": ["NX-FIN-001"],
        "answerable": True,
        "grounding_terms": ["invoice", "payment", "supplier"],
    },
    {
        "case_id": "PROCEDURE-OPS-LOCKOUT",
        "question": "What energy isolation procedure is required before servicing equipment?",
        "user_role": "operations_manager",
        "expected_relevant_chunk_ids": [
            "NX-OPS-002_lockout-tagout-procedure_3"
        ],
        "expected_document_ids": ["NX-OPS-002"],
        "answerable": True,
        "grounding_terms": ["isolate", "energy"],
    },
    {
        "case_id": "PROCEDURE-OPS-RECEIVING",
        "question": "What should warehouse staff inspect while unloading an incoming delivery?",
        "user_role": "operations_manager",
        "expected_relevant_chunk_ids": [
            "NX-OPS-001_goods-receipt-and-warehouse-receiving_2"
        ],
        "expected_document_ids": ["NX-OPS-001"],
        "answerable": True,
        "grounding_terms": ["checks", "unloading", "delivery"],
    },
]


def _read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _evaluation_cases(chunks_by_id, source_questions):
    cases = []
    for question in source_questions:
        expected_ids = question["expected_relevant_chunk_ids"]
        expected_docs = sorted(
            {chunks_by_id[chunk_id]["doc_id"] for chunk_id in expected_ids}
            if all(chunk_id in chunks_by_id for chunk_id in expected_ids)
            else set()
        )
        role = "employee"
        if expected_docs:
            role = next(
                (
                    candidate_role
                    for prefix, candidate_role in ROLE_BY_PREFIX.items()
                    if expected_docs[0].startswith(prefix)
                ),
                "admin",
            )

        cases.append(
            {
                "case_id": question["question_id"],
                "question": question["question"],
                "user_role": role,
                "expected_relevant_chunk_ids": expected_ids,
                "expected_document_ids": expected_docs,
                "answerable": question["answerable"],
                "source_expected_answer": question.get("expected_answer"),
            }
        )

    return cases + ADDITIONAL_CASES


def _score_for(method, result):
    score_key = {
        "semantic": "semantic_score",
        "bm25": "bm25_score",
        "hybrid": "rrf_score",
    }[method]
    return result.get(score_key)


def _result_record(method, results):
    records = []
    for rank, result in enumerate(results[:TOP_K], start=1):
        record = {
            "rank": rank,
            "chunk_id": result["chunk_id"],
            "document_id": result.get("metadata", {}).get("doc_id"),
            "score": _score_for(method, result),
        }
        if method == "semantic":
            record["distance"] = result.get("distance")
        records.append(record)
    return records


def _reciprocal_rank(results, relevant_ids):
    for rank, result in enumerate(results[:TOP_K], start=1):
        if result["chunk_id"] in relevant_ids:
            return 1 / rank
    return 0.0


@pytest.fixture(scope="session")
def chunks():
    return _read_json(CHUNKS_PATH)


@pytest.fixture(scope="session")
def chunks_by_id(chunks):
    return {chunk["chunk_id"]: chunk for chunk in chunks}


@pytest.fixture(scope="session")
def access_rules():
    return _read_json(ACCESS_RULES_PATH)


@pytest.fixture(scope="session")
def source_questions():
    return _read_json(EVALUATION_DATASET_PATH)["questions"]


@pytest.fixture(scope="session")
def evaluation_cases(chunks_by_id, source_questions):
    return _evaluation_cases(chunks_by_id, source_questions)


@pytest.fixture(scope="session")
def vector_store():
    return VectorStore()


@pytest.fixture(scope="session")
def retrieval_runs(vector_store, evaluation_cases):
    runs = []
    search_methods = {
        "semantic": vector_store.semantic_search,
        "bm25": vector_store.keyword_search,
        "hybrid": vector_store.hybrid_search,
    }

    for case in evaluation_cases:
        method_results = {}
        latencies = {}
        for method, search in search_methods.items():
            started = time.perf_counter()
            results = search(
                query=case["question"],
                user_role=case["user_role"],
                top_k=TOP_K,
            )
            latencies[method] = (time.perf_counter() - started) * 1000
            method_results[method] = results

        expected_ids = set(case["expected_relevant_chunk_ids"])
        expected_ranks = {}
        for method, results in method_results.items():
            expected_ranks[method] = next(
                (
                    rank
                    for rank, result in enumerate(results[:TOP_K], start=1)
                    if result["chunk_id"] in expected_ids
                ),
                None,
            )

        runs.append(
            {
                "case": case,
                "raw_results": method_results,
                "latencies_ms": latencies,
                "expected_ranks": expected_ranks,
            }
        )

    return runs


@pytest.fixture(scope="session")
def permission_audit(vector_store, access_rules):
    methods = {
        "semantic": vector_store.semantic_search,
        "bm25": vector_store.keyword_search,
        "hybrid": vector_store.hybrid_search,
    }
    violations = {method: 0 for method in methods}
    roles = access_rules["roles"]

    def count_violations(method, role, results):
        count = 0
        for result in results:
            document_id = result.get("metadata", {}).get("doc_id")
            rule = access_rules["documents"].get(
                document_id, access_rules["default_policy"]
            )
            if role not in rule.get("allowed_roles", ["admin"]):
                count += 1
        violations[method] += count

    for role in roles:
        for method, search in methods.items():
            results = search(
                query="password account security procedure",
                user_role=role,
                top_k=5,
            )
            count_violations(method, role, results)

    unauthorized_query = "invoice processing payment terms"
    for method, search in methods.items():
        results = search(
            query=unauthorized_query,
            user_role="intern",
            top_k=10,
        )
        count_violations(method, "intern", results)

    expected_access = {
        ("finance_manager", "invoice processing payment terms"): "NX-FIN-001",
        ("hr_manager", "remote work days allowed per week"): "NX-HR-002",
        ("it_admin", "password security requirements"): "NX-IT-002",
    }
    retrieval_checks = {}
    for (role, query), expected_doc in expected_access.items():
        retrieval_checks[f"{role}:{expected_doc}"] = {}
        for method, search in methods.items():
            results = search(query=query, user_role=role, top_k=10)
            count_violations(method, role, results)
            retrieval_checks[f"{role}:{expected_doc}"][method] = any(
                result.get("metadata", {}).get("doc_id") == expected_doc
                for result in results
            )

    finance_document_ids = {
        document_id
        for document_id, rule in access_rules["documents"].items()
        if rule.get("department") == "Finance"
    }
    intern_finance_excluded = {}
    for method, search in methods.items():
        results = search(
            query=unauthorized_query,
            user_role="intern",
            top_k=10,
        )
        returned_ids = {
            result.get("metadata", {}).get("doc_id") for result in results
        }
        intern_finance_excluded[method] = not bool(
            returned_ids & finance_document_ids
        )

    return {
        "violation_counts": violations,
        "expected_document_retrieval": retrieval_checks,
        "intern_finance_excluded": intern_finance_excluded,
        "role_count": len(roles),
    }


def test_evaluation_cases_are_grounded_in_existing_chunks(
    evaluation_cases, chunks_by_id, source_questions
):
    source_answers = {
        question["question_id"]: question.get("expected_answer", "")
        for question in source_questions
    }
    assert len(evaluation_cases) >= 25

    for case in evaluation_cases:
        expected_ids = case["expected_relevant_chunk_ids"]
        assert case["answerable"] == bool(expected_ids), (
            f"answerability mismatch in {case['case_id']}"
        )
        assert set(case) >= {
            "question",
            "user_role",
            "expected_relevant_chunk_ids",
            "expected_document_ids",
            "answerable",
        }, f"required evaluation fields missing in {case['case_id']}"

        actual_document_ids = set()
        for chunk_id in expected_ids:
            assert chunk_id in chunks_by_id, (
                f"unknown expected chunk ID in {case['case_id']}: {chunk_id}"
            )
            chunk = chunks_by_id[chunk_id]
            actual_document_ids.add(chunk["doc_id"])

            grounding_terms = case.get("grounding_terms", [])
            if not grounding_terms:
                answer = source_answers.get(case["case_id"], "")
                answer_tokens = {
                    token
                    for token in re.findall(r"\b\w+\b", answer.lower())
                    if len(token) >= 4
                }
                matching_terms = {
                    token for token in answer_tokens if token in chunk["content"].lower()
                }
                assert len(matching_terms) >= min(3, len(answer_tokens)), (
                    f"source-answer grounding check failed for {case['case_id']} "
                    f"and chunk {chunk_id}"
                )
            else:
                grounded_text = (
                    chunk["content"] + " " + chunk["heading_path"]
                ).lower()
                assert all(
                    term.lower() in grounded_text
                    for term in grounding_terms
                ), f"content grounding check failed for {case['case_id']} and {chunk_id}"

        assert actual_document_ids == set(case["expected_document_ids"]), (
            f"expected document IDs do not match chunk metadata in {case['case_id']}"
        )


def test_all_retrieval_paths_return_authorized_results(permission_audit):
    assert permission_audit["role_count"] == 11
    for method, count in permission_audit["violation_counts"].items():
        assert count == 0, f"{method} returned {count} unauthorized chunks"
        assert permission_audit["intern_finance_excluded"][method], (
            f"{method} returned Finance documents to an intern"
        )

    for target, methods in permission_audit["expected_document_retrieval"].items():
        for method, retrieved in methods.items():
            assert retrieved, f"{method} did not retrieve the permitted document for {target}"


def test_missing_access_metadata_uses_restrictive_default(access_rules):
    class FakeEmbeddings:
        def tolist(self):
            return [[0.0, 0.0]]

    class FakeEmbeddingModel:
        def generate_embeddings(self, texts):
            return FakeEmbeddings()

        def generate_single_embedding(self, text):
            return FakeEmbeddings()

    class FakeCollection:
        def __init__(self):
            self.metadatas = []
            self.last_where = None

        def upsert(self, ids, documents, embeddings, metadatas):
            self.metadatas = metadatas

        def count(self):
            return len(self.metadatas)

        def query(self, query_embeddings, n_results, where):
            self.last_where = where
            return {
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            }

    synthetic_chunk = {
        "chunk_id": "synthetic-missing-access-rule",
        "doc_id": "SYNTHETIC-MISSING-RULE",
        "title": "Synthetic test fixture",
        "heading_path": "Fixture",
        "content": "syntheticdefaultsentinel",
        "metadata": {},
    }
    second_synthetic_chunk = {
        **synthetic_chunk,
        "chunk_id": "synthetic-unrelated-chunk",
        "doc_id": "SYNTHETIC-UNRELATED",
        "content": "unrelatedfixturetext",
    }
    third_synthetic_chunk = {
        **synthetic_chunk,
        "chunk_id": "synthetic-another-unrelated-chunk",
        "doc_id": "SYNTHETIC-ANOTHER-UNRELATED",
        "content": "anotherunrelatedfixturetext",
    }
    assert synthetic_chunk["doc_id"] not in access_rules["documents"]
    assert second_synthetic_chunk["doc_id"] not in access_rules["documents"]
    assert third_synthetic_chunk["doc_id"] not in access_rules["documents"]

    store = VectorStore.__new__(VectorStore)
    store.collection = FakeCollection()
    store.embedding_model = FakeEmbeddingModel()
    store.chunks = [
        synthetic_chunk,
        second_synthetic_chunk,
        third_synthetic_chunk,
    ]

    store.add_documents([synthetic_chunk])
    expected_roles = access_rules["default_policy"]["allowed_roles"]
    assert store.collection.metadatas[0]["allowed_roles"] == expected_roles

    intern_results = store.keyword_search(
        "syntheticdefaultsentinel", user_role="intern", top_k=5
    )
    admin_results = store.keyword_search(
        "syntheticdefaultsentinel", user_role="admin", top_k=5
    )
    assert not intern_results, "missing access rules did not deny an intern"
    assert [result["chunk_id"] for result in admin_results] == [
        synthetic_chunk["chunk_id"]
    ]

    store.semantic_search("syntheticdefaultsentinel", user_role="intern")
    assert store.collection.last_where == {
        "allowed_roles": {"$contains": "intern"}
    }


def test_hybrid_results_use_rrf_and_respect_top_k(retrieval_runs):
    for run in retrieval_runs:
        semantic = run["raw_results"]["semantic"]
        bm25 = run["raw_results"]["bm25"]
        hybrid = run["raw_results"]["hybrid"]
        assert len(hybrid) <= TOP_K

        hybrid_ids = [result["chunk_id"] for result in hybrid]
        assert len(hybrid_ids) == len(set(hybrid_ids)), (
            f"duplicate hybrid chunks in {run['case']['case_id']}"
        )
        assert all(
            hybrid[index]["rrf_score"] >= hybrid[index + 1]["rrf_score"]
            for index in range(len(hybrid) - 1)
        ), f"hybrid scores are not descending in {run['case']['case_id']}"

        expected_rrf = {}
        semantic_ranks = {}
        keyword_ranks = {}
        for rank, result in enumerate(semantic, start=1):
            chunk_id = result["chunk_id"]
            semantic_ranks[chunk_id] = rank
            expected_rrf[chunk_id] = expected_rrf.get(chunk_id, 0) + (
                1 / (RRF_CONSTANT + rank)
            )
        for rank, result in enumerate(bm25, start=1):
            chunk_id = result["chunk_id"]
            keyword_ranks[chunk_id] = rank
            expected_rrf[chunk_id] = expected_rrf.get(chunk_id, 0) + (
                1 / (RRF_CONSTANT + rank)
            )

        for result in hybrid:
            chunk_id = result["chunk_id"]
            expected_score = round(expected_rrf[chunk_id], 6)
            assert math.isclose(
                result["rrf_score"], expected_score, abs_tol=1e-6
            ), f"incorrect RRF score in {run['case']['case_id']} for {chunk_id}"
            if chunk_id in semantic_ranks:
                assert result.get("semantic_rank") == semantic_ranks[chunk_id]
            if chunk_id in keyword_ranks:
                assert result.get("keyword_rank") == keyword_ranks[chunk_id]


def test_bm25_returns_no_results_without_matching_terms(vector_store):
    results = vector_store.keyword_search(
        "zzqvnonmatchingretrievaltoken", user_role="admin", top_k=5
    )
    assert not results, "BM25 returned chunks for a no-match query"


def test_legacy_keyword_and_hybrid_wrappers_enforce_roles(
    vector_store, access_rules
):
    keyword_search = KeywordSearch()
    hybrid_search = HybridSearch.__new__(HybridSearch)
    hybrid_search.vector_store = vector_store
    hybrid_search.keyword_search = keyword_search

    query = "invoice processing payment terms"
    keyword_results = keyword_search.search(
        query=query, user_role="intern", top_k=10
    )
    hybrid_results = hybrid_search.search(
        query=query, user_role="intern", top_k=10
    )
    finance_document_ids = {
        document_id
        for document_id, rule in access_rules["documents"].items()
        if rule.get("department") == "Finance"
    }

    for method, results in (
        ("legacy BM25", keyword_results),
        ("legacy hybrid", hybrid_results),
    ):
        returned_ids = {
            result.get("metadata", {}).get("doc_id") for result in results
        }
        assert not returned_ids.intersection(finance_document_ids), (
            f"{method} returned Finance documents to an intern"
        )


def _build_report(retrieval_runs, permission_audit):
    answerable_runs = [
        run for run in retrieval_runs if run["case"]["answerable"]
    ]
    report_metrics = {}

    for method in ("semantic", "bm25", "hybrid"):
        recall_at_5 = []
        recall_at_10 = []
        reciprocal_ranks = []
        latencies = []

        for run in retrieval_runs:
            latencies.append(run["latencies_ms"][method])

        for run in answerable_runs:
            relevant_ids = set(run["case"]["expected_relevant_chunk_ids"])
            results = run["raw_results"][method]
            top_5_ids = {result["chunk_id"] for result in results[:5]}
            top_10_ids = {result["chunk_id"] for result in results[:10]}
            recall_at_5.append(
                len(top_5_ids & relevant_ids) / len(relevant_ids)
            )
            recall_at_10.append(
                len(top_10_ids & relevant_ids) / len(relevant_ids)
            )
            reciprocal_ranks.append(
                _reciprocal_rank(results, relevant_ids)
            )

        report_metrics[method] = {
            "recall_at_5": sum(recall_at_5) / len(recall_at_5),
            "recall_at_10": sum(recall_at_10) / len(recall_at_10),
            "mrr_at_10": sum(reciprocal_ranks) / len(reciprocal_ranks),
            "average_latency_ms": sum(latencies) / len(latencies),
            "permission_violations": permission_audit["violation_counts"][
                method
            ],
        }

    query_reports = []
    for run in retrieval_runs:
        case = run["case"]
        top10 = {
            method: _result_record(method, run["raw_results"][method])
            for method in ("semantic", "bm25", "hybrid")
        }
        query_reports.append(
            {
                "case_id": case["case_id"],
                "question": case["question"],
                "user_role": case["user_role"],
                "expected_relevant_chunk_ids": case[
                    "expected_relevant_chunk_ids"
                ],
                "expected_document_ids": case["expected_document_ids"],
                "answerable": case["answerable"],
                "expected_chunk_rank_at_10": run["expected_ranks"],
                "top5_chunk_ids": {
                    method: [record["chunk_id"] for record in records[:5]]
                    for method, records in top10.items()
                },
                "results_top10": top10,
                "latency_ms": run["latencies_ms"],
            }
        )

    return {
        "evaluation_question_count": len(retrieval_runs),
        "answerable_question_count": len(answerable_runs),
        "unanswerable_question_count": len(retrieval_runs)
        - len(answerable_runs),
        "metric_method": {
            "recall_at_k": "Macro-average over answerable questions of "
            "|retrieved_top_k intersect expected_ids| / |expected_ids|.",
            "mrr_at_10": "Mean reciprocal rank of the first expected chunk "
            "within the first 10 results; a miss contributes 0.",
            "average_latency_ms": "Mean wall-clock retrieval time per query "
            "over all answerable and unanswerable evaluation questions.",
            "permission_violations": "Count of returned chunks not permitted "
            "for the querying role in the role matrix and targeted checks.",
        },
        "metrics": report_metrics,
        "permission_audit": {
            "roles_tested": permission_audit["role_count"],
            "expected_document_retrieval": permission_audit[
                "expected_document_retrieval"
            ],
            "intern_finance_excluded": permission_audit[
                "intern_finance_excluded"
            ],
        },
        "queries": query_reports,
    }


def test_retrieval_comparison_report(retrieval_runs, permission_audit):
    report = _build_report(retrieval_runs, permission_audit)


    # Enforce minimum retrieval quality in CI.
    quality_thresholds = {
        "semantic": {
            "recall_at_5": 0.90,
            "mrr_at_10": 0.85,
        },
        "bm25": {
            "recall_at_5": 0.80,
            "mrr_at_10": 0.65,
        },
        "hybrid": {
            "recall_at_5": 0.85,
            "mrr_at_10": 0.80,
        },
    }

    for method, thresholds in quality_thresholds.items():
        metrics = report["metrics"][method]

        for metric_name, minimum in thresholds.items():
            assert metrics[metric_name] >= minimum, (
                f"{method} {metric_name} is below threshold: "
                f"{metrics[metric_name]:.4f} < {minimum:.4f}"
            )

        assert metrics["permission_violations"] == 0, (
            f"{method} has permission violations!"
        )

    assert report["evaluation_question_count"] >= 25

    report_path = os.environ.get("RAG_EVAL_REPORT_PATH")
    if report_path:
        output_path = Path(report_path)
        if not output_path.is_absolute():
            output_path = BASE_DIR / output_path
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    print(
        json.dumps(
            {
                "evaluation_question_count": report[
                    "evaluation_question_count"
                ],
                "answerable_question_count": report[
                    "answerable_question_count"
                ],
                "metrics": report["metrics"],
                "permission_audit": report["permission_audit"],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
