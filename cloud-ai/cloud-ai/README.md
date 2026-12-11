# Sentiment analysis in Docker

Train: `docker compose run --rm --build train`
Start the app: `docker compose up -d --build app`, then open http://localhost:5000

Retrain: change `data/sentiment.tsv` (format: `pos` or `neg`, a tab, the text) and run the train command again.
The app picks up the new model by itself. A model scoring below `MIN_ACCURACY` is not saved.

Test: `pip install -r app/requirements.txt pytest`, then `cd app` and `python -m pytest`

Data and example: https://github.com/u0118137/docker_examples (AI - 01 - NLP Sentiment Analysis),
based on https://github.com/dmoonat/sentiment-analysis. The code here is a simplified rewrite made with AI help.
