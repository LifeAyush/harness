import pytest
from fastapi.testclient import TestClient

from apps.api.main import app


@pytest.fixture()
def client(project, monkeypatch):
    monkeypatch.setenv("HARNESS_MODEL", "demo")
    monkeypatch.setenv("HARNESS_ROOT", str(project))
    with TestClient(app) as c:
        yield c


def test_health_lists_model_and_tools(client):
    assert client.get("/health").json() == {"status": "ok", "model": "demo", "tools": ["filesystem.list", "filesystem.read"]}


def test_run_returns_answer_and_trace(client):
    res = client.post("/v1/runs", json={"task": "Which Python files contain FastAPI endpoints?"})
    assert res.status_code == 200
    data = res.json()
    assert data["stop_reason"] == "final_answer" and data["iterations"] == 3
    assert "app/main.py" in data["answer"] and "app/users.py" in data["answer"]
    assert data["steps"][1]["data"]["name"] == "filesystem.list"
    assert data["usage"]["prompt"] > 0


def test_run_respects_max_iterations(client):
    data = client.post("/v1/runs", json={"task": "anything", "max_iterations": 1}).json()
    assert data["stop_reason"] == "max_iterations" and data["answer"] is None


@pytest.mark.parametrize("body", [{}, {"task": ""}, {"task": "x", "max_iterations": 0}])
def test_bad_requests_are_rejected(client, body):
    assert client.post("/v1/runs", json=body).status_code == 422


def test_sqlite_store_is_chosen_by_config(project, tmp_path, monkeypatch):
    from core.session import SQLiteEventStore

    db = tmp_path / "events.db"
    monkeypatch.setenv("HARNESS_MODEL", "demo")
    monkeypatch.setenv("HARNESS_ROOT", str(project))
    monkeypatch.setenv("HARNESS_EVENT_STORE", "sqlite")
    monkeypatch.setenv("HARNESS_EVENT_DB", str(db))
    with TestClient(app) as c:
        run_id = c.post("/v1/runs", json={"task": "Which Python files contain FastAPI endpoints?"}).json()["run_id"]
    reopened = SQLiteEventStore(db)
    events = reopened.read(run_id)
    assert events[0].type == "session_created" and events[-1].stop_reason == "final_answer"
    reopened.close()


def test_default_store_is_in_memory(client):
    from core.session import InMemoryEventStore

    assert isinstance(client.app.state.store, InMemoryEventStore)
    assert client.post("/v1/runs", json={"task": "x"}).json()["run_id"]


def test_events_endpoint_returns_ordered_events(client):
    run_id = client.post("/v1/runs", json={"task": "Which Python files contain FastAPI endpoints?"}).json()["run_id"]
    res = client.get(f"/v1/runs/{run_id}/events")
    assert res.status_code == 200
    body = res.json()
    assert body["run_id"] == run_id
    events = body["events"]
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert events[0]["type"] == "session_created" and events[-1]["type"] == "session_completed"
    assert events[-1]["stop_reason"] == "final_answer"
    assert all(e["session_id"] == run_id for e in events)


def test_events_endpoint_unknown_run_is_404(client):
    res = client.get("/v1/runs/does-not-exist/events")
    assert res.status_code == 404


def test_events_endpoint_only_returns_that_runs_events(client):
    a = client.post("/v1/runs", json={"task": "first"}).json()["run_id"]
    b = client.post("/v1/runs", json={"task": "second"}).json()["run_id"]
    assert a != b
    assert {e["session_id"] for e in client.get(f"/v1/runs/{a}/events").json()["events"]} == {a}
