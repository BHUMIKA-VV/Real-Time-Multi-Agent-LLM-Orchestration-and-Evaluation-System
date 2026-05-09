from app.planner import plan_query


def test_planner_returns_dynamic_agents():
    class DummyContext:
        query = "Compare the strengths and weaknesses of retrieval-based versus generation-based approaches for LLM systems."

    plan = plan_query(DummyContext())
    assert "agents" in plan
    assert any(a["name"] == "retrieval" for a in plan["agents"])
    assert any(a["name"] == "critique" for a in plan["agents"])
    assert "graph" in plan
    assert isinstance(plan["graph"], dict)


def test_planner_includes_estimates():
    class DummyContext:
        query = "How should we build a secure multi-agent orchestration system?"

    plan = plan_query(DummyContext())
    for agent in plan["agents"]:
        assert "estimated_tokens" in agent
        assert "estimated_cost" in agent
        assert "risk_level" in agent
