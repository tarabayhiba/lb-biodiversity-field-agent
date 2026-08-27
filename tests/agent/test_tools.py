import agent.tools as tools_mod


def test_registry_has_all_four_tools():
    registry = tools_mod.build_registry()
    assert set(registry) == {
        "classify_species", "rag_lookup", "get_occurrence_data", "extract_threat_report",
    }


def test_rag_lookup_wrapper_success(monkeypatch):
    monkeypatch.setattr(
        tools_mod, "rag_lookup",
        lambda query, k=5: [{"chunk": "c", "source": "s", "score": 0.9}],
    )
    registry = tools_mod.build_registry()
    result = registry["rag_lookup"].run({"query": "vulture status"})
    assert result == {"results": [{"chunk": "c", "source": "s", "score": 0.9}]}


def test_rag_lookup_wrapper_missing_query():
    registry = tools_mod.build_registry()
    result = registry["rag_lookup"].run({})
    assert "error" in result


def test_rag_lookup_wrapper_catches_exceptions(monkeypatch):
    def boom(query, k=5):
        raise RuntimeError("chroma down")
    monkeypatch.setattr(tools_mod, "rag_lookup", boom)
    registry = tools_mod.build_registry()
    result = registry["rag_lookup"].run({"query": "x"})
    assert "chroma down" in result["error"]


def test_get_occurrence_data_wrapper_defaults(monkeypatch):
    captured = {}
    def fake(region="LB", species=None):
        captured["region"] = region
        captured["species"] = species
        return {"counts": {"total": 1}}
    monkeypatch.setattr(tools_mod, "get_occurrence_data", fake)
    registry = tools_mod.build_registry()
    result = registry["get_occurrence_data"].run({})
    assert captured == {"region": "LB", "species": None}
    assert result == {"counts": {"total": 1}}


def test_classify_species_wrapper_without_image():
    registry = tools_mod.build_registry(image=None)
    result = registry["classify_species"].run({})
    assert "error" in result


def test_classify_species_wrapper_with_image(monkeypatch):
    monkeypatch.setattr(
        tools_mod, "classify_species",
        lambda image: {"species": "aquila_heliaca", "confidence": 0.92, "top3": []},
    )
    registry = tools_mod.build_registry(image="fake_image_handle")
    result = registry["classify_species"].run({})
    assert result["species"] == "aquila_heliaca"


def test_extract_threat_report_wrapper_success(monkeypatch):
    monkeypatch.setattr(
        tools_mod, "extract_threat_report",
        lambda text: {"species": ["White Stork"], "location": "Akkar", "threat_type": "illegal_shooting", "date": "2023-04-09"},
    )
    registry = tools_mod.build_registry()
    result = registry["extract_threat_report"].run({"text": "some report"})
    assert result == {
        "species": ["White Stork"], "location": "Akkar",
        "threat_type": "illegal_shooting", "date": "2023-04-09",
    }


def test_extract_threat_report_wrapper_missing_text():
    registry = tools_mod.build_registry()
    result = registry["extract_threat_report"].run({})
    assert "error" in result


def test_extract_threat_report_wrapper_catches_exceptions(monkeypatch):
    def boom(text):
        raise RuntimeError("adapter not found")
    monkeypatch.setattr(tools_mod, "extract_threat_report", boom)
    registry = tools_mod.build_registry()
    result = registry["extract_threat_report"].run({"text": "x"})
    assert "adapter not found" in result["error"]


def test_extract_threat_report_wrapper_parse_error(monkeypatch):
    monkeypatch.setattr(
        tools_mod, "extract_threat_report",
        lambda text: {
            "species": [], "location": None, "threat_type": None, "date": None,
            "_raw_output": "garbage", "_parse_error": True,
        },
    )
    registry = tools_mod.build_registry()
    result = registry["extract_threat_report"].run({"text": "x"})
    assert "error" in result
