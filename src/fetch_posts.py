from typing import List, Dict
from .reddit_client import make_reddit


def fetch_discussion_posts(subreddit_name: str = "wallstreetbets", flair: str = "Discussion", target: int = 25, fetch_limit: int = 400) -> List[Dict]:
    """Fetch up to `target` posts from `subreddit_name` whose link flair matches `flair`.

    Returns a list of dicts with keys `id`, `title`, `text`.
    """
    reddit = make_reddit()
    sub = reddit.subreddit(subreddit_name)
    results = []
    flair_norm = (flair or "").strip().lower()
    for submission in sub.new(limit=fetch_limit):
        lf = submission.link_flair_text or ""
        if lf.strip().lower() == flair_norm:
            results.append({"id": submission.id, "title": submission.title, "text": submission.selftext or ""})
            if len(results) >= target:
                break
    return results
