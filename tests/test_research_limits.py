from graph import MAX_RESEARCH_ROUNDS, should_continue


def test_research_stops_at_configured_round_limit():
    assert should_continue({"research_score": 7.0, "research_iterations": MAX_RESEARCH_ROUNDS}) == "writer"


def test_research_stops_early_when_evidence_score_is_high():
    assert should_continue({"research_score": 8.0, "research_iterations": 1}) == "writer"


def test_research_continues_below_score_and_round_limit():
    assert should_continue({"research_score": 7.0, "research_iterations": 1}) == "planner"
