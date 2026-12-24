PY := .venv/bin/python
CIQ := .venv/bin/contractiq
PROJECT ?= your-gcp-project
REGION ?= europe-west4
IMAGE := $(REGION)-docker.pkg.dev/$(PROJECT)/contractiq/api:$(shell git rev-parse --short HEAD)

.PHONY: setup data dev grid second-pass report test api snapshot docker-build docker-run docker-stop deploy open-cloud

setup:            ## venv + all extras
	python3 -m venv .venv && .venv/bin/pip install -e ".[dev,report,tracing,llamaparse,docling]"

data:             ## download CUAD, profile, stratified selection, scanned variants
	$(CIQ) download && $(CIQ) select && $(CIQ) scan

dev:              ## cheap prompt-iteration loop on the dev split
	$(CIQ) run --parsers pypdf --models deepseek/deepseek-v4.1-flash --split dev --max-spend 1

grid:             ## full experiment grid (see scripts/run_grid.sh)
	scripts/run_grid.sh

second-pass:      ## second-pass experiment: first pass on fresh contracts, then the re-read
	$(CIQ) run --split tune --models deepseek/deepseek-v4.1-flash --max-spend 1 --workers 8
	$(CIQ) run --split holdout --models deepseek/deepseek-v4.1-flash --max-spend 1 --workers 8
	$(CIQ) second-pass --split tune --model deepseek/deepseek-v4.1-flash --max-spend 1 --workers 8
	$(CIQ) second-pass --split holdout --model deepseek/deepseek-v4.1-flash --max-spend 1 --workers 8
	$(CIQ) second-pass --split test --parser pypdf --model deepseek/deepseek-v4.1-flash --max-spend 1 --workers 8

report:           ## REPORT.md + reports/*.png
	$(CIQ) report

test:
	$(PY) -m pytest -q

api:
	.venv/bin/uvicorn contractiq.api.main:app --reload --port 8080

snapshot:         ## freeze benchmark DB for the container's /metrics
	@if [ -f data/contractiq.duckdb ]; then cp data/contractiq.duckdb data/results.duckdb; \
	else echo "No benchmark database yet: /metrics will be empty (run make grid to fill it)"; fi

docker-build: snapshot
	docker build -t contractiq:latest .

docker-run:       ## test UI + API on http://localhost:8080
	docker rm -f contractiq 2>/dev/null || true
	docker run -d --name contractiq --restart unless-stopped -p 127.0.0.1:8080:8080 --env-file .env \
	  -v contractiq-data:/app/var contractiq:latest
	@echo "Open http://localhost:8080"

docker-stop:      ## stop the container (results stay in the contractiq-data volume)
	docker rm -f contractiq

deploy: snapshot  ## build here, push, and deploy privately to Cloud Run (one-time setup: README section 9)
	docker build --platform linux/amd64 --provenance=false -t $(IMAGE) .
	gcloud auth print-access-token | docker login -u oauth2accesstoken --password-stdin https://$(REGION)-docker.pkg.dev
	docker push $(IMAGE)
	gcloud run deploy contractiq --image $(IMAGE) --project $(PROJECT) --region $(REGION) \
	  --service-account contractiq-api@$(PROJECT).iam.gserviceaccount.com \
	  --memory 2Gi --cpu 2 --timeout 600 --concurrency 8 --max-instances 1 --no-allow-unauthenticated \
	  --set-env-vars CIQ_MODELS=deepseek/deepseek-v4.1-flash,CIQ_VISION_MODEL=google/gemini-3.1-flash-lite,CIQ_MAX_SPEND_USD=5,ARIZE_PROJECT_NAME=contractiq \
	  --set-secrets OPENROUTER_API_KEY=openrouter-api-key:latest,ARIZE_API_KEY=arize-api-key:latest,ARIZE_SPACE_ID=arize-space-id:latest

open-cloud:       ## open the private Cloud Run service on http://localhost:8090
	gcloud run services proxy contractiq --project $(PROJECT) --region $(REGION) --port 8090
