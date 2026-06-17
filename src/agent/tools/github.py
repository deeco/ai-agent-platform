from langchain_core.tools import tool
from github import Github


@tool
def github_issues(repo: str, token: str, state: str = "open") -> str:
    """List GitHub issues for a repository."""
    gh = Github(token)
    issues = gh.get_repo(repo).get_issues(state=state)
    return "\n".join(f"#{i.number}: {i.title}" for i in issues)
