SHELL := /bin/bash
DATA_DIR ?= $(PWD)/data
RUNS_DIR ?= $(PWD)/runs
export DATA_DIR RUNS_DIR

.PHONY: help build prep smoke latency ceiling failure test bundle clean status \
        paper2-streams paper2-smoke paper2-tables paper3-venv paper3-eval paper3-tables pack-paper3
P2RUN = docker run --rm -v "$(PWD)":/app -v "$(DATA_DIR)":/data -v "$(RUNS_DIR)":/runs -w /app rtbi/app:local
# Paper 3 is offline analysis of saved scores: a native venv (scikit-learn, scipy), not the app image.
P3PY = .venv-paper3/bin/python
P3CELLS ?= results/ec2-paper2/runs/paper2/cells

help:
	@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

build: ## build all images
	docker compose build
	docker compose --profile flink build

prep: ## sessionize RetailRocket -> data/prepped/replay.parquet (expects data/raw/events.csv)
	@test -f $(DATA_DIR)/raw/events.csv || { echo "put events.csv at $(DATA_DIR)/raw/"; exit 1; }
	docker compose --profile offline run --rm prep

test: ## in-process pipeline test, no Kafka needed (runs in the app image: same pins as EC2)
	docker run --rm -v "$(PWD)":/app -v "$(DATA_DIR)":/data -w /app rtbi/app:local \
	  python tests/test_pipeline.py /data/prepped/replay.parquet

status: ## EC2 run: host state, last boot-log lines, and status.json once the campaign ends
	@cd terraform && ID=$$(terraform output -raw instance_id) && B=$$(terraform output -raw results_bucket) && \
	  R=$${AWS_REGION:-us-east-1} && \
	  echo "host $$ID: $$(aws ec2 describe-instances --region $$R --instance-ids $$ID \
	    --query 'Reservations[0].Instances[0].State.Name' --output text)" && \
	  echo "--- last boot-log lines (console output lags a few minutes):" && \
	  aws ec2 get-console-output --region $$R --instance-id $$ID --latest --output text --query Output \
	    | tr -d '\r' | grep -E 'rtbi bootstrap|RUN |campaign=|draining|FATAL|FAILED|aborted|giving up' \
	    | sed 's/.*cloud-init\[[0-9]*\]: //' | tail -5 ; \
	  echo "--- s3://$$B/{paper1,paper2}/status.json:" && \
	  { aws s3 cp --region $$R s3://$$B/paper1/status.json - 2>/dev/null \
	    || aws s3 cp --region $$R s3://$$B/paper2/status.json - 2>/dev/null \
	    || echo "not there yet: still running, or it failed before uploading (see boot log above)"; }

pack-paper1: ## hand-over folder + zip for Paper 1 (manuscript, tables, scripts, run reports)
	bash tools/pack_paper.sh paper1

pack-paper2: ## hand-over folder + zip for Paper 2
	bash tools/pack_paper.sh paper2

pack-paper3: ## hand-over folder + zip for Paper 3
	bash tools/pack_paper.sh paper3

paper3-venv: ## Paper 3: native Python venv with the analysis libraries
	python3.11 -m venv .venv-paper3 && $(P3PY) -m pip install -q pandas pyarrow numpy scikit-learn scipy

paper3-eval: ## Paper 3: decision analysis + CM validation from saved cell scores into paper3-decision-thresholds/generated
	$(P3PY) paper3-decision-thresholds/scripts/decision_table.py --cells $(P3CELLS) --streams-dir $(DATA_DIR)/streams --check 10
	$(P3PY) paper3-decision-thresholds/scripts/decision_eval.py --cells $(P3CELLS) --streams-dir $(DATA_DIR)/streams
	$(P3PY) paper3-decision-thresholds/scripts/cm_validate.py --streams-dir $(DATA_DIR)/streams

paper3-tables: ## Paper 3: TeX tables and plot data from paper3-decision-thresholds/generated/*.csv
	$(P3PY) paper3-decision-thresholds/scripts/tables.py

paper2-streams: ## Paper 2: event-time feature streams (rr + rees46 if prepped) x 4 windows
	@for ds in rr rees46; do src=$$([ $$ds = rr ] && echo prepped || echo prepped_rees46); \
	  [ -f "$(DATA_DIR)/$$src/replay.parquet" ] || { echo "no $$src/replay.parquet, skipping $$ds"; continue; }; \
	  for w in 5 1 15 30; do $(P2RUN) python paper2-online-learning/scripts/make_streams.py \
	    --replay /data/$$src/replay.parquet --name $$ds --window-min $$w --out-dir /data/streams; done; done

paper2-smoke: ## Paper 2: 50k-record sanity sweep (HAT + LR on rr_w5) into runs/paper2/smoke
	$(P2RUN) python paper2-online-learning/scripts/run_sweep.py --blocks A --datasets rr --learners hat,lr \
	  --max-records 50000 --workers 2 --streams-dir /data/streams --out-dir /runs/paper2/smoke

paper2-tables: ## Paper 2: tables and plot data from runs/paper2 into paper2-online-learning/generated
	$(P2RUN) python paper2-online-learning/scripts/drift_eval.py --cells /runs/paper2/cells --streams-dir /data/streams --out /runs/paper2/drift
	$(P2RUN) python paper2-online-learning/scripts/tables.py --cells /runs/paper2/cells --drift /runs/paper2/drift --out paper2-online-learning/generated

smoke: ## 1-minute local-processor sanity run (NOT reportable)
	bash experiments/run_campaign.sh smoke

latency: ## full latency sweep (Flink; reportable)
	bash experiments/run_campaign.sh latency

ceiling: ## throughput ceiling ramp
	bash experiments/run_campaign.sh ceiling

failure: ## fault injection campaign
	bash experiments/run_campaign.sh failure

bundle: ## tarball for terraform's repo_s3_uri
	@# git archive is the preferred path: the bundle then corresponds to a commit, and
	@# run_campaign.sh stamps that sha into every result file. Fall back to a staged copy,
	@# which works with both GNU tar and macOS bsdtar (bsdtar has no --transform).
	@if git rev-parse HEAD >/dev/null 2>&1; then \
	  git archive --format=tar.gz --prefix=rtbi/ -o /tmp/rtbi.tar.gz HEAD; \
	  echo "bundled from git $$(git rev-parse --short HEAD)"; \
	else \
	  echo "WARNING: not a git repository -- results will be stamped git_sha=nogit."; \
	  echo "         Run 'git init && git add -A && git commit -m initial' for traceable runs."; \
	  rm -rf /tmp/rtbi-stage && mkdir -p /tmp/rtbi-stage/rtbi; \
	  tar -cf - --exclude ./runs --exclude ./data --exclude ./.git --exclude '*.pyc' \
	      --exclude __pycache__ . | tar -xf - -C /tmp/rtbi-stage/rtbi; \
	  tar -czf /tmp/rtbi.tar.gz -C /tmp/rtbi-stage rtbi; \
	  rm -rf /tmp/rtbi-stage; \
	fi
	@tar -tzf /tmp/rtbi.tar.gz | head -1 | grep -q '^rtbi/' \
	  || { echo "FATAL: bundle is not rooted at rtbi/ (userdata strips one component)"; exit 1; }
	@echo "aws s3 cp /tmp/rtbi.tar.gz s3://YOUR-BUCKET/rtbi.tar.gz"

clean:
	docker compose --profile flink --profile local --profile external --profile load \
	  down -v --remove-orphans
