from pathlib import Path

from nodes.local_retriever import retrieve_local_evidence


def test_retrieves_relevant_local_text_with_source_label(tmp_path: Path):
    (tmp_path / "maintenance-manual.txt").write_text(
        "The hydraulic pump can overheat when its filter is blocked. "
        "Inspect the filter and check hydraulic fluid level before restarting.",
        encoding="utf-8",
    )
    (tmp_path / "travel-policy.txt").write_text(
        "Employees should submit travel expenses within thirty days.",
        encoding="utf-8",
    )

    evidence = retrieve_local_evidence(
        "What should I inspect if the hydraulic pump overheats?",
        directory=tmp_path,
        k=2,
    )

    assert evidence
    assert evidence[0]["source_type"] == "local_document"
    assert "maintenance-manual.txt" in evidence[0]["url"]
    assert "hydraulic pump" in evidence[0]["claims"][0]


def test_empty_document_directory_returns_no_evidence(tmp_path: Path):
    assert retrieve_local_evidence("anything", directory=tmp_path) == []
