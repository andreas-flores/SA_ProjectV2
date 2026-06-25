import os
import praw


def make_reddit():
    """Create and return a PRAW Reddit instance using environment variables."""
    client_id = os.environ.get("REDDIT_CLIENT_ID")
    client_secret = os.environ.get("REDDIT_CLIENT_SECRET")
    user_agent = os.environ.get("REDDIT_USER_AGENT", "sa_project_v1")
    if not client_id or not client_secret:
        raise EnvironmentError("REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET must be set in environment")
    return praw.Reddit(client_id=client_id, client_secret=client_secret, user_agent=user_agent)
