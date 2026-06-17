from langchain_core.tools import tool
from atlassian import Jira


@tool
def jira_search(jql: str, url: str, username: str, token: str) -> str:
    """Search Jira issues using JQL."""
    jira = Jira(url=url, username=username, password=token)
    issues = jira.jql(jql)["issues"]
    return "\n".join(f"{i['key']}: {i['fields']['summary']}" for i in issues)
