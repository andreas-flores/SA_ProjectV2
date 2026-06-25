# Reddit → FinBERT Sentiment Pipeline

Fetches the last N posts with flair "Discussion" from a subreddit, runs local FinBERT inference (`ProsusAI/finbert`), and writes a CSV with probabilities and predicted sentiment.

Setup
1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Populate `.env` from `.env.example` with your Reddit credentials and (optional) HF token.

Run

```bash
python -m src.cli --subreddit wallstreetbets --flair Discussion --target 25 --out-raw raw.csv --out-final final.csv
```
# SA_ProjectV2
Using reddit posts and sentiment analysis to analyze market sentiment
