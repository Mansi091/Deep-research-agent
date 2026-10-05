from fastapi.testclient import TestClient

import app as madra_app
from nodes import local_retriever
from nodes.local_retriever import retrieve_local_evidence


client = TestClient(madra_app.app)


def test_uploaded_text_document_is_available_to_local_retriever(tmp_path, monkeypatch):
    monkeypatch.setattr(madra_app, "DOCUMENTS_DIR", tmp_path)
    monkeypatch.setattr(local_retriever, "DOCUMENTS_DIR", tmp_path)

    response = client.post(
        "/documents",
        files={
            "file": (
                "hydraulic-manual.txt",
                b"Hydraulic pump overheating can be caused by a blocked return filter.",
                "text/plain",
            )
        },
    )

    assert response.status_code == 201
    saved_name = response.json()["filename"]
    assert (tmp_path / saved_name).exists()

    evidence = retrieve_local_evidence("hydraulic pump blocked filter", directory=tmp_path)

    assert evidence
    assert saved_name in evidence[0]["url"]
    assert "return filter" in evidence[0]["claims"][0]
