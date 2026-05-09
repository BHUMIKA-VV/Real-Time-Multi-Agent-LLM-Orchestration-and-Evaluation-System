from app.evals import _score_case


def test_score_case_with_expected_keywords():
    case = {
        "id": "t1",
        "category": "baseline",
        "query": "What is 2+2?",
        "expected_keywords": ["4", "four"],
        "required_citations": [],
    }
    output = "The answer is 4."
    scores = _score_case(case, output, provenance=[], critique_issues=[])
    assert scores["answer_correctness"]["score"] == 1.0


def test_score_case_penalizes_missing_keywords():
    case = {
        "id": "t2",
        "category": "baseline",
        "query": "Define retrieval augmented generation.",
        "expected_keywords": ["retrieval", "generation"],
        "required_citations": [],
    }
    output = "A technique for models."
    scores = _score_case(case, output, provenance=[], critique_issues=[])
    assert scores["answer_correctness"]["score"] < 1.0
