def get_all_tools():
    tools = []
    try:
        from .sql import sql_query; tools.append(sql_query)
    except ImportError:
        pass
    try:
        from .github import github_issues; tools.append(github_issues)
    except ImportError:
        pass
    try:
        from .jira import jira_search; tools.append(jira_search)
    except ImportError:
        pass
    try:
        from .databricks import databricks_sql; tools.append(databricks_sql)
    except ImportError:
        pass
    try:
        from .aws import aws_s3_list; tools.append(aws_s3_list)
    except ImportError:
        pass
    return tools
