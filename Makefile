.PHONY: apply smoke clean help

help:
	@echo "Targets:"
	@echo "  apply  -- run full pipeline"
	@echo "  smoke  -- run CI smoke test"
	@echo "  clean  -- remove generated files"

apply:
	python apply.py

smoke:
	MODEL_HUB_ID=distilbert-base-uncased-finetuned-sst-2-english \
	CORPUS_PATH=data/tech_news_articles_smoke.csv \
	OUTPUT_PATH=predictions_smoke.csv \
	python apply.py --smoke

clean:
	rm -f predictions.csv predictions_smoke.csv