import pytest
from unittest.mock import MagicMock

from knowledge import search_legislation, knowledge_base


def test_search_legislation_returns_documents(monkeypatch):
    """Перевіряє, що інструмент повертає знайдені документи."""

    mock_query = MagicMock(return_value={
        "documents": [[
            "Документ 1: Стаття 115 КЗпП",
            "Документ 2: Стаття 116 КЗпП",
            "Документ 3: Стаття 233 КЗпП"
        ]]
    })

    monkeypatch.setattr(knowledge_base, "query", mock_query)

    result = search_legislation.invoke({
        "query": "невиплата зарплати"
    })

    assert "Стаття 115 КЗпП" in result
    assert "Стаття 116 КЗпП" in result
    assert "Стаття 233 КЗпП" in result


def test_search_legislation_joins_documents_with_separator(monkeypatch):
    """Перевіряє формат об'єднання документів."""

    mock_query = MagicMock(return_value={
        "documents": [["Документ 1", "Документ 2", "Документ 3"]]
    })

    monkeypatch.setattr(knowledge_base, "query", mock_query)

    result = search_legislation.invoke({
        "query": "строки виплати зарплати"
    })

    assert result == "Документ 1\n---\nДокумент 2\n---\nДокумент 3"


def test_search_legislation_calls_chroma_with_correct_arguments(monkeypatch):
    """Перевіряє, що переданий запит надходить до ChromaDB."""

    mock_query = MagicMock(return_value={
        "documents": [["Знайдений документ"]]
    })

    monkeypatch.setattr(knowledge_base, "query", mock_query)

    query = "строки звернення до суду"

    search_legislation.invoke({"query": query})

    mock_query.assert_called_once_with(
        query_texts=[query],
        n_results=3
    )


def test_search_legislation_returns_empty_string_when_no_documents(monkeypatch):
    """Перевіряє поведінку, коли ChromaDB не повернула документів."""

    mock_query = MagicMock(return_value={
        "documents": [[]]
    })

    monkeypatch.setattr(knowledge_base, "query", mock_query)

    result = search_legislation.invoke({
        "query": "невідомий запит"
    })

    assert result == ""


def test_knowledge_base_contains_documents():
    """Перевіряє, що база знань була наповнена документами."""

    assert knowledge_base.count() >= 8