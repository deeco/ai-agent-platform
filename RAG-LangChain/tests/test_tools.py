from unittest.mock import MagicMock, patch


def test_sql_tool_executes_query():
    with patch("src.agent.tools.sql.create_engine") as mock_engine:
        mock_conn = MagicMock()
        mock_conn.__enter__ = MagicMock(return_value=mock_conn)
        mock_conn.__exit__ = MagicMock(return_value=False)
        mock_conn.execute.return_value.fetchall.return_value = [("row1",)]
        mock_engine.return_value.connect.return_value = mock_conn

        from src.agent.tools.sql import sql_query
        result = sql_query.invoke({"query": "SELECT 1", "connection_string": "sqlite://"})
    assert "row1" in result


def test_github_tool_lists_issues():
    with patch("src.agent.tools.github.Github") as MockGH:
        mock_repo = MagicMock()
        mock_issue = MagicMock()
        mock_issue.title = "Test issue"
        mock_issue.number = 1
        mock_repo.get_issues.return_value = [mock_issue]
        MockGH.return_value.get_repo.return_value = mock_repo

        from src.agent.tools.github import github_issues
        result = github_issues.invoke({"repo": "owner/repo", "token": "fake"})
    assert "Test issue" in result
