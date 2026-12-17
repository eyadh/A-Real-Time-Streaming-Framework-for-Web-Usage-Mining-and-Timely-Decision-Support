#!/usr/bin/env bash
# Scripted experiment campaign. Nothing in the paper is produced by hand.
#
#   ./run_campaign.sh latency      # window x variant x rate sweep
#   ./run_campaign.sh ceiling      # throughput ceiling ramp
#   ./run_campaign.sh failure      # fault injection
#   ./run_campaign.sh session      # session-so-far features and per-event scoring
#   ./run_campaign.sh capacity-embedded | capacity-external   # 600 s capacity runs
#   ./run_campaign.sh cluster      # three brokers, broker loss, parallelism 4
#   ./run_campaign.sh rev-a | rev-b   # the revision campaigns, one host each
#   ./run_campaign.sh smoke        # 2-minute sanity check, NOT reportable
#
# Every run is repeated REPEATS times (default 3) and the repeat index is part of run_id,
# so variance across repeats can be reported. A single run per cell is not publishable.

set -Eeuo pipefail
shopt -s inherit_errexit 2>/dev/null || true

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

CAMPAIGN="${1:-smoke}"
REPEATS="${REPEATS:-3}"
RUNS_DIR="${RUNS_DIR:-$ROOT/runs}"
DATA_DIR="${DATA_DIR:-$ROOT/data}"
S3_BUCKET="${S3_BUCKET:-}"
S3_PREFIX="${S3_PREFIX:-paper1}"
CAMPAIGN_ID="${CAMPAIGN_ID:-$(date -u +%Y%m%dT%H%M%SZ)-$CAMPAIGN}"
# In a git checkout ask git; in a `make bundle` tarball (no .git) read GIT_SHA, which
# `git archive` fills in via export-subst (.gitattributes).
GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || cat "$ROOT/GIT_SHA" 2>/dev/null || echo nogit)"

export RUNS_DIR DATA_DIR
mkdir -p "$RUNS_DIR"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }

require_dataset() {
  [[ -f "$DATA_DIR/prepped/replay.parquet" ]] || {
    log "FATAL: $DATA_DIR/prepped/replay.parquet missing. Run: make prep"; exit 1; }
  local sub
  sub=$(python3 -c "import json;print(json.load(open('$DATA_DIR/prepped/manifest.json'))['max_sessions'])")
  if [[ "$CAMPAIGN" != smoke* && "$sub" != "0" ]]; then
    log "FATAL: dataset is subsampled (max_sessions=$sub). Not valid for paper runs."; exit 1
  fi
}

quiesce_check() {
  # A noisy host destroys tail latency. Refuse to run a reportable campaign on one.
  local load ncpu
  load=$(awk '{print $1}' /proc/loadavg)
  ncpu=$(nproc)
  if awk -v l="$load" -v n="$ncpu" 'BEGIN{exit !(l > n*0.2)}'; then
    log "FATAL: host load ${load} too high for ${ncpu} CPUs. Quiesce the host first."
    [[ "${ALLOW_NOISY:-0}" == "1" ]] || exit 1
  fi
  if [[ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor ]]; then
    local gov; gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
    [[ "$gov" == "performance" ]] || log "WARNING: cpufreq governor is '$gov', not 'performance'."
  fi
}

stack_up() {
  local profiles="$1"
  log "bringing up stack (profiles: $profiles)"
  if [[ "${CLUSTER:-0}" == "1" ]]; then
    # Three brokers on the one host: the quorum needs two of them before any is healthy.
    docker compose --profile cluster up -d kafka kafka2 kafka3
  fi
  # shellcheck disable=SC2086
  docker compose $profiles up -d --wait kafka
  docker compose run --rm kafka-init >/dev/null
}

stack_down() {
  docker compose --profile flink --profile local --profile external --profile load \
    --profile cluster down -v --remove-orphans >/dev/null 2>&1 || true
}

# Three brokers, every topic replicated three times, a write needs two in-sync replicas.
cluster_on() {
  export CLUSTER=1 RF=3 MIN_ISR=2 QUORUM_VOTERS="1@kafka:9093,2@kafka2:9093,3@kafka3:9093" \
         BOOTSTRAP_SERVERS="kafka:9092,kafka2:9092,kafka3:9092"
}

# Keep what explains a failover: container logs, the Flink job's restart count, exception
# history and checkpoint statistics. Called before stack_down removes the containers.
save_diag() {
  local d="$RUNS_DIR/$1/diag" svc jid
  mkdir -p "$d"
  for svc in jobmanager taskmanager oml kafka kafka2 kafka3; do
    docker compose --profile flink --profile external --profile cluster \
      logs --no-color "$svc" 2>/dev/null | gzip > "$d/$svc.log.gz" || true
  done
  jid=$( { curl -sf localhost:8081/jobs/overview || true; } | jq -r '.jobs[0].jid // empty' 2>/dev/null || true)
  [[ -n "$jid" ]] || return 0
  curl -sf "localhost:8081/jobs/$jid" > "$d/job.json" || true
  curl -sf "localhost:8081/jobs/$jid/exceptions?maxExceptions=50" > "$d/exceptions.json" || true
  curl -sf "localhost:8081/jobs/$jid/checkpoints" > "$d/checkpoints.json" || true
  curl -sf "localhost:8081/jobs/$jid/metrics?get=numRestarts,fullRestarts" > "$d/restarts.json" || true
}

submit_flink_job() {
  local window_s="$1" variant="$2" parallelism="$3" ckpt_ms="$4"
  docker compose --profile flink up -d --wait jobmanager taskmanager
  docker compose --profile flink exec -T jobmanager \
    /opt/flink/bin/flink run -d -py /opt/rtbi/processor/flink_job.py \
      --bootstrap "${BOOTSTRAP_SERVERS:-kafka:9092}" --window-s "$window_s" --variant "$variant" \
      --parallelism "$parallelism" --checkpoint-ms "$ckpt_ms" --features "${FEATURES:-window}" \
      --checkpoint-storage "${CKPT_STORAGE:-filesystem}" --state-ttl-s "${STATE_TTL_S:-60}"
  sleep 20   # let the job reach RUNNING and the consumer group stabilise
}

one_run() {
  local run_id="$1" window_s="$2" variant="$3" rate="$4" mode="$5" \
        duration="$6" parallelism="$7" ckpt_ms="$8" processor="$9"

  log "RUN $run_id | proc=$processor variant=$variant window=${window_s}s rate=${rate}/s dur=${duration}s"
  export RUN_ID="$run_id" WINDOW_S="$window_s" VARIANT="$variant" \
         RATE="$rate" MODE="$mode" DURATION_S="$duration"
  mkdir -p "$RUNS_DIR/$run_id"

  stack_up ""
  docker compose up -d --wait collector

  if [[ "$processor" == "flink" ]]; then
    submit_flink_job "$window_s" "$variant" "$parallelism" "$ckpt_ms"
  else
    docker compose --profile local up -d processor-local
    sleep 10
  fi
  [[ "$variant" == "external" ]] && { docker compose --profile external up -d oml; sleep 5; }

  # FAULT=kill_broker: one of the three brokers is killed (SIGKILL) 120 s in and stays down.
  # FAULT=kill_tm: the Flink TaskManager is killed 120 s in and started again 10 s later, so
  # the job recovers from its last file-system checkpoint. kill_tm_broker: both, 30 s apart.
  case "${FAULT:-}" in
    kill_broker|kill_tm_broker)
      ( sleep "${FAULT_AT:-120}"; log "killing broker kafka2"
        docker compose --profile cluster kill kafka2 || true ) & ;;
  esac
  case "${FAULT:-}" in
    kill_tm|kill_tm_broker)
      local tm_at=$(( ${FAULT_AT:-120} + $([[ "${FAULT}" == kill_tm_broker ]] && echo 30 || echo 0) ))
      ( sleep "$tm_at"; log "killing the Flink TaskManager"
        docker compose --profile flink kill taskmanager || true; sleep 10
        docker compose --profile flink up -d taskmanager || true ) & ;;
  esac
  # Direct backlog and throughput (lag.csv) and per-container CPU and memory (stats.csv).
  docker rm -f rtbi-sampler >/dev/null 2>&1 || true
  docker compose --profile offline run -d --rm --name "rtbi-sampler" -v "$HERE:/experiments:ro" \
    analyze python /experiments/sampler.py --bootstrap "${BOOTSTRAP_SERVERS:-kafka:9092}" \
      --out "/runs/$run_id" >/dev/null || log "sampler did not start for $run_id"
  ( set +e +o pipefail; while :; do
      docker stats --no-stream --format '{{.Name}},{{.CPUPerc}},{{.MemUsage}}' 2>/dev/null \
        | sed "s/^/$(date +%s),/" >> "$RUNS_DIR/$run_id/stats.csv"; sleep 3
    done ) &
  local stats_pid=$!
  docker compose --profile load run --rm producer

  log "draining (window=${window_s}s, waiting $((window_s * 3 + 30))s)"
  sleep $((window_s * 3 + 30))
  kill "$stats_pid" 2>/dev/null || true
  docker stop -t 10 rtbi-sampler >/dev/null 2>&1 || true
  # The collector writes its file on SIGTERM. A long high-rate run holds millions of decisions,
  # and the default 10 s grace killed it mid-write, so give it time.
  docker compose stop -t 900 collector >/dev/null
  docker compose wait collector >/dev/null 2>&1 || true

  local reportable=()
  [[ "$processor" == "flink" ]] && reportable=(--reportable)

  docker compose --profile offline run --rm \
    -e RUN_ID="$run_id" analyze \
    python analysis/analyze.py \
      --run-dir "/runs/$run_id" --out-dir "/runs/$run_id/results" --run-id "$run_id" \
      --dataset-manifest /data/prepped/manifest.json --emit-phase2 \
      ${reportable[@]+"${reportable[@]}"} \
      --config "$(jq -nc --arg p "$processor" --arg v "$variant" \
                   --argjson w "$window_s" --argjson r "$rate" --arg m "$mode" \
                   --argjson par "$parallelism" --argjson ck "$ckpt_ms" \
                   --arg git "$GIT_SHA" --arg camp "$CAMPAIGN_ID" \
                   --arg f "${FEATURES:-window}" --arg loop "${LOOP:-0}" \
                   --arg cs "${CKPT_STORAGE:-filesystem}" --arg ttl "${STATE_TTL_S:-60}" \
                   --arg replay "${REPLAY:-/data/prepped/replay.parquet}" \
                   --arg lr "${LABEL_RELEASE:-signal}" \
                   --arg brokers "${CLUSTER:+3}" --arg fault "${FAULT:-}" --argjson dur "$duration" \
                   '{processor:$p,variant:$v,window_s:$w,rate:$r,mode:$m,
                     parallelism:$par,checkpoint_ms:$ck,git_sha:$git,campaign:$camp,
                     features:$f,loop:$loop,brokers:($brokers|if .=="" then 1 else 3 end),
                     fault:$fault,duration_s:$dur,checkpoint_storage:$cs,
                     state_ttl_s:($ttl|tonumber),replay:$replay,label_release:$lr}')" \
    > "$RUNS_DIR/$run_id/analyze.log" 2>&1 || log "analyze failed for $run_id (see analyze.log)"
  # Small per-run summaries, so the raw parquets can stay in S3: the backlog digest and, for
  # per-event runs, the record-by-record reconciliation of expected and collected decisions.
  docker compose --profile offline run --rm -v "$HERE:/experiments:ro" \
    -v "$ROOT/paper1-streaming-framework/scripts:/p1scripts:ro" analyze \
    sh -c "python /p1scripts/revision_tables.py digest /runs/$run_id; \
           [ $window_s -eq 0 ] && python /experiments/reconcile.py /runs/$run_id || true" \
    >> "$RUNS_DIR/$run_id/analyze.log" 2>&1 || log "digest failed for $run_id"

  save_diag "$run_id"
  stack_down
  # Ship each run as soon as it is done (nothing is being measured now), so a later failure
  # of the host or the campaign loses nothing.
  if [[ -n "${SYNC_URI:-}" ]]; then
    aws s3 sync "$RUNS_DIR/$run_id" "$SYNC_URI/$run_id/" --exclude "model_state/*" \
      --only-show-errors || log "sync failed for $run_id"
  fi
}

# Session-so-far features against per-window features, and no window at all (w=0: one decision
# per event). The per-window cells repeat the latency campaign on this host, so the comparison
# does not mix hosts.
campaign_session() {
  local rep variant w rate
  for rep in $(seq 1 "${SESSION_REPEATS:-3}"); do
    for variant in external embedded; do
      for w in 5 15 30; do
        for FEATURES in window session; do
          export FEATURES
          one_run "ses_${FEATURES}_${variant}_w${w}_r1000_rep${rep}" \
            "$w" "$variant" 1000 rate 240 1 30000 flink
        done
      done
      export FEATURES=session
      for rate in 100 1000 5000; do
        one_run "ses_event_${variant}_w0_r${rate}_rep${rep}" 0 "$variant" "$rate" rate 240 1 30000 flink
      done
    done
  done
}

# Capacity of the framework as reported (session features, 15 s windows): 600 s runs, the
# dataset replayed in a loop, so every rate sees 40 window closings. VARIANTS picks placements.
campaign_capacity() {
  local rep variant rate
  export FEATURES=session LOOP=1
  for rep in $(seq 1 "$REPEATS"); do
    for variant in ${VARIANTS:-external embedded}; do
      for rate in ${RATES:-2000 3000 4000 5000 6000 8000 10000}; do
        one_run "cap_${variant}_w15_r${rate}_rep${rep}" 15 "$variant" "$rate" rate 600 1 30000 flink
      done
    done
  done
}

# Control for the failovers of the earlier campaigns: the same runs (per-window features,
# 120 s, dataset not looped) with checkpoints in the JobManager's memory as then, and with the
# checkpoint directory. Only the first should fail checkpoints and restart.
campaign_ckpt_check() {
  local rep variant
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      for CKPT_STORAGE in jobmanager filesystem; do
        export CKPT_STORAGE
        one_run "ckc_${CKPT_STORAGE}_${variant}_w15_r3000_rep${rep}" 15 "$variant" 3000 rate 120 1 30000 flink
      done
    done
  done
  export CKPT_STORAGE=filesystem
}

# The latency cells that were not sustainable in the first campaign (60 s windows at 1,000
# ev/s, everything at 10,000 ev/s), measured again with the checkpoint directory. The dataset
# is looped so that 10,000 ev/s lasts the whole run.
campaign_latency_redo() {
  local rep variant w
  export LOOP=1
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      one_run "lat2_${variant}_w60_r1000_rep${rep}" 60 "$variant" 1000 rate 240 1 30000 flink
      for w in 5 15 30 60; do
        one_run "lat2_${variant}_w${w}_r10000_rep${rep}" "$w" "$variant" 10000 rate 240 1 30000 flink
      done
    done
  done
}

# Three brokers (replication 3, min in-sync 2) on the one host, external placement:
# a baseline, the loss of one broker, and Flink parallelism 4 at higher rates.
campaign_cluster() {
  local rep rate
  cluster_on
  export FEATURES=session
  for rep in $(seq 1 "$REPEATS"); do
    if [[ "${P4_ONLY:-0}" != "1" ]]; then
      one_run "clu_base_r1000_rep${rep}" 15 external 1000 rate 240 1 30000 flink
      FAULT=kill_broker one_run "clu_kill_r1000_rep${rep}" 15 external 1000 rate 240 1 30000 flink
    fi
    for rate in ${RATES:-4000 6000 8000 10000}; do
      LOOP=1 one_run "clu_p4_r${rate}_rep${rep}" 15 external "$rate" rate 600 4 30000 flink
    done
  done
}

# ---- Revision for Systems (systems-4774024), reviewer 2. Every run now carries the window's
# due time (S3/S3b), lag.csv and stats.csv.

# Latency grid again with the due-time stamp (Tables 4-5, Fig. 2 on consistent boundaries).
campaign_r2_lat() {
  local rep variant w rate
  export LOOP=1 FEATURES=window
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      for w in 5 15 30 60; do
        for rate in 100 1000 10000; do
          one_run "r2lat_${variant}_w${w}_r${rate}_rep${rep}" "$w" "$variant" "$rate" rate 240 1 30000 flink
        done
      done
    done
  done
}

# Capacity (session features, 15 s windows, 600 s), both placements.
campaign_r2_cap() {
  local rep variant rate
  export FEATURES=session LOOP=1
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      for rate in 2000 3000 4000 5000 6000 8000 10000; do
        one_run "r2cap_${variant}_w15_r${rate}_rep${rep}" 15 "$variant" "$rate" rate 600 1 30000 flink
      done
    done
  done
}

# Replication and parallelism varied one at a time (external placement): brokers 1|3 x p 1|4.
campaign_r2_scale() {
  local rep b par rate
  export FEATURES=session LOOP=1
  for rep in $(seq 1 3); do
    for b in 1 3; do
      for par in 1 4; do
        for rate in 4000 6000 8000; do
          ( [[ $b == 3 ]] && cluster_on
            one_run "r2sc_b${b}_p${par}_r${rate}_rep${rep}" 15 external "$rate" rate 600 "$par" 30000 flink )
        done
      done
    done
  done
}

# Session-state retention: 60 s against 1,800 s (never expires within a run), 600 s runs.
campaign_r2_state() {
  local rep variant ttl
  export FEATURES=session LOOP=1
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      for ttl in 60 1800; do
        export STATE_TTL_S=$ttl
        one_run "r2st_${variant}_t${ttl}_w15_r1000_rep${rep}" 15 "$variant" 1000 rate 600 1 30000 flink
        one_run "r2st_${variant}_t${ttl}_w15_r4000_rep${rep}" 15 "$variant" 4000 rate 600 1 30000 flink
        one_run "r2st_${variant}_t${ttl}_w0_r1000_rep${rep}" 0 "$variant" 1000 rate 600 1 30000 flink
      done
    done
  done
  export STATE_TTL_S=60
}

# Forced recovery and broker loss, per-event scoring so every decision can be reconciled; then
# 30-minute runs near each placement's capacity.
campaign_r2_long() {
  local rep variant fault rate
  export FEATURES=session LOOP=1
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      for fault in none kill_tm kill_broker kill_tm_broker; do
        ( cluster_on; [[ $fault == none ]] || export FAULT=$fault
          one_run "r2ft_${variant}_${fault}_w0_r1000_rep${rep}" 0 "$variant" 1000 rate 240 1 30000 flink )
      done
    done
  done
  for rep in 1 2; do
    for rate in 5000 6000; do
      one_run "r2long_embedded_w15_r${rate}_rep${rep}" 15 embedded "$rate" rate 1800 1 30000 flink
    done
    for rate in 8000 10000; do
      one_run "r2long_external_w15_r${rate}_rep${rep}" 15 external "$rate" rate 1800 1 30000 flink
    done
  done
}

# Unfiltered traffic: single-event sessions kept, purchases and later events kept (flagged).
campaign_r2_unf() {
  local rep variant rate
  if [[ ! -f "$DATA_DIR/prepped_unf/replay.parquet" ]]; then
    docker compose --profile offline run --rm prep python prep/prepare_retailrocket.py \
      --events /data/raw/events.csv --out-dir /data/prepped_unf --min-session-events 1 \
      --keep-post-purchase
  fi
  export FEATURES=session LOOP=1 REPLAY=/data/prepped_unf/replay.parquet
  for rep in $(seq 1 3); do
    for variant in external embedded; do
      for rate in 1000 4000 6000 8000 10000; do
        one_run "r2unf_${variant}_w15_r${rate}_rep${rep}" 15 "$variant" "$rate" rate 600 1 30000 flink
      done
    done
  done
}

campaign_latency() {
  for rep in $(seq 1 "$REPEATS"); do
    for variant in external embedded; do
      for window_s in 5 15 30 60; do
        for rate in 100 1000 10000; do
          one_run "lat_${variant}_w${window_s}_r${rate}_rep${rep}" \
            "$window_s" "$variant" "$rate" rate "${DURATION_S:-240}" 1 30000 flink
        done
      done
    done
  done
}

# Capacity curve behind the latency campaign: same window, parallelism 1, both placements.
# 120 s keeps 10k ev/s inside the 1.31 M-event dataset (180 s ran it dry at >= 10k and the
# 40k-80k runs fell entirely inside the warmup). Parallelism 4 was dropped: with one stateful
# OML instance the external path does not scale with Flink parallelism, and embedded at
# parallelism 4 would run four diverging models, a different system.
campaign_ceiling() {
  for rep in $(seq 1 "$REPEATS"); do
    for variant in external embedded; do
      for rate in 2000 3000 4000 5000 6000 8000 10000; do
        one_run "ceil_${variant}_w15_r${rate}_rep${rep}" 15 "$variant" "$rate" rate 120 1 30000 flink
      done
    done
  done
}

# At a sustainable rate (1,000 ev/s at parallelism 1, from the latency campaign). At 5,000 ev/s
# the job sat at the capacity edge, so runs tipped into overload at random and the comparison
# measured that, not checkpointing or recovery.
FAILURE_RATE=1000
campaign_failure() {
  for rep in $(seq 1 "$REPEATS"); do
    for ckpt in 10000 30000 60000; do
      one_run "ckpt${ckpt}_r${FAILURE_RATE}_rep${rep}" 15 external "$FAILURE_RATE" rate 240 1 "$ckpt" flink
    done
    # Broker kill mid-run. Zero message loss is the pass condition, not low latency.
    export RUN_ID="fail_broker_r${FAILURE_RATE}_rep${rep}" WINDOW_S=15 VARIANT=external \
           RATE="$FAILURE_RATE" MODE=rate DURATION_S=240
    mkdir -p "$RUNS_DIR/$RUN_ID"
    stack_up ""; docker compose up -d --wait collector
    submit_flink_job 15 external 1 30000
    docker compose --profile external up -d oml; sleep 5
    ( sleep 120; log "killing broker"; docker compose restart kafka ) &
    docker compose --profile load run --rm producer
    sleep 90; docker compose stop collector >/dev/null
    docker compose --profile offline run --rm -e RUN_ID="$RUN_ID" analyze \
      python analysis/analyze.py --run-dir "/runs/$RUN_ID" \
        --out-dir "/runs/$RUN_ID/results" --run-id "$RUN_ID" --reportable \
        --config "{\"fault\":\"broker_restart\",\"git_sha\":\"$GIT_SHA\"}" \
      > "$RUNS_DIR/$RUN_ID/analyze.log" 2>&1 || true
    stack_down
  done
}

campaign_smoke() {
  one_run "smoke_local" 5 external 500 rate 60 1 30000 local
}

# Functional checks of the newer paths on a laptop; none of this is reportable.
campaign_smoke_flink() {   # session state in a window, then no window; dataset looped
  FEATURES=session one_run smoke_flink_session 5 embedded 200 rate 60 1 30000 flink
  FEATURES=session LOOP=1 one_run smoke_flink_event 0 external 200 rate 60 1 30000 flink
}
campaign_smoke_cluster() { # three brokers, one killed 20 s in (local processor)
  cluster_on
  FAULT=kill_broker FAULT_AT=20 one_run smoke_cluster 5 external 300 rate 60 1 30000 local
}

# Paper 2: offline learner sweep on event-time feature streams. No Kafka, no Flink; everything
# runs in the app image with the repo, data and runs bind-mounted. Cells are resumable, so a
# background S3 sync (when S3_BUCKET is set) makes partial progress survive a host failure.
campaign_paper2() {
  local run="docker run --rm -v $ROOT:/app -v $DATA_DIR:/data -v $RUNS_DIR:/runs -w /app rtbi/app:local"
  mkdir -p "$DATA_DIR/streams" "$RUNS_DIR/paper2"
  local ds src w
  for ds in rr rees46; do
    src=$([[ $ds == rr ]] && echo prepped || echo prepped_rees46)
    [[ -f "$DATA_DIR/$src/replay.parquet" ]] || { log "no $src/replay.parquet; skipping $ds"; continue; }
    for w in 5 1 15 30; do
      [[ -f "$DATA_DIR/streams/${ds}_w${w}/features.parquet" ]] && continue
      $run python paper2-online-learning/scripts/make_streams.py --replay "/data/$src/replay.parquet" \
        --name "$ds" --window-min "$w" --out-dir /data/streams
    done
  done
  # No cart-remove ablation: REES46 Oct-Nov 2019 contain no remove_from_cart events (checked).

  local sync_pid=""
  if [[ -n "$S3_BUCKET" ]]; then
    ( while sleep 600; do
        aws s3 sync "$RUNS_DIR/paper2" "s3://$S3_BUCKET/$S3_PREFIX/runs/paper2/" --only-show-errors
      done ) &
    sync_pid=$!
  fi
  local workers=$(( $(nproc) - 2 )); (( workers < 1 )) && workers=1
  $run python paper2-online-learning/scripts/run_sweep.py --blocks A,B,C,D,E --workers "$workers" \
    --streams-dir /data/streams --out-dir /runs/paper2/cells || log "sweep reported failed cells"
  $run python paper2-online-learning/scripts/run_sweep.py --cost-pass \
    --streams-dir /data/streams --out-dir /runs/paper2/cells || log "cost pass reported failures"
  $run python paper2-online-learning/scripts/drift_eval.py --cells /runs/paper2/cells \
    --streams-dir /data/streams --out /runs/paper2/drift || log "drift_eval failed"
  [[ -n "$sync_pid" ]] && kill "$sync_pid" 2>/dev/null || true
}

# Dump container logs before stack_down removes them; otherwise a failed `up --wait` leaves
# nothing to debug but "container exited (1)".
trap 'log "campaign aborted"; docker compose --profile flink --profile local --profile external \
  logs --no-color --tail 40 2>/dev/null || true; stack_down' ERR INT TERM

require_dataset
[[ "$CAMPAIGN" == smoke* ]] || quiesce_check

log "campaign=$CAMPAIGN id=$CAMPAIGN_ID git=$GIT_SHA repeats=$REPEATS"
case "$CAMPAIGN" in
  latency) campaign_latency ;;
  ceiling) campaign_ceiling ;;
  session) campaign_session ;;
  capacity-embedded) VARIANTS=embedded campaign_capacity ;;
  capacity-external) VARIANTS=external campaign_capacity ;;
  cluster) campaign_cluster ;;
  ckpt-check) campaign_ckpt_check ;;
  latency-redo) campaign_latency_redo ;;
  # One host each for the revision; a failed part does not stop the next one.
  # (The pause lets the load average settle for the next part's quiesce check.)
  # The 8,000 and 10,000 ev/s cells again: their decisions were lost to the collector's grace.
  topup-a) export RATES="8000 10000"; bash "$0" capacity-embedded || log "failed"; exit 0 ;;
  topup-b) export RATES="8000 10000" P4_ONLY=1
           for c in capacity-external cluster; do bash "$0" "$c" || log "$c failed"; sleep 180; done; exit 0 ;;
  rev-a) for c in ckpt-check session latency-redo capacity-embedded; do bash "$0" "$c" || log "$c failed"; sleep 180; done; exit 0 ;;
  rev-b) for c in cluster capacity-external; do bash "$0" "$c" || log "$c failed"; sleep 180; done; exit 0 ;;
  r2-lat) campaign_r2_lat ;;
  r2-cap) campaign_r2_cap ;;
  r2-scale) campaign_r2_scale ;;
  r2-state) campaign_r2_state ;;
  r2-long) campaign_r2_long ;;
  r2-unf) campaign_r2_unf ;;
  smoke-r2w) FEATURES=window one_run r2smoke_win 5 embedded 200 rate 60 1 10000 flink
             FEATURES=session one_run r2smoke_ses 5 external 200 rate 60 1 10000 flink ;;
  smoke-r2) FEATURES=session LOOP=1 FAULT=kill_tm FAULT_AT=40 \
            one_run r2smoke_event 0 external 200 rate 90 1 10000 flink ;;
  failure) campaign_failure ;;
  smoke)   campaign_smoke ;;
  smoke-flink) campaign_smoke_flink ;;
  smoke-cluster) campaign_smoke_cluster ;;
  paper2)  campaign_paper2 ;;
  *) log "unknown campaign: $CAMPAIGN"; exit 2 ;;
esac

# ---- aggregate + ship ------------------------------------------------------
# Runs in the app image (RUNS_DIR is mounted at /runs), not on the host python: same pinned
# pandas everywhere, and nothing to install on the host. Paper 2 has no run reports to aggregate.
[[ "$CAMPAIGN" == "paper2" ]] || \
docker compose --profile offline run --rm -v "$HERE:/experiments:ro" analyze \
  python /experiments/aggregate.py --runs-dir /runs \
    --out "/runs/summary_${CAMPAIGN_ID}.csv" --campaign "$CAMPAIGN_ID"

if [[ -n "$S3_BUCKET" ]]; then
  log "uploading to s3://$S3_BUCKET/$S3_PREFIX/$CAMPAIGN_ID/"
  aws s3 sync "$RUNS_DIR" "s3://$S3_BUCKET/$S3_PREFIX/$CAMPAIGN_ID/" \
    --exclude "*/model_state/*" --only-show-errors
  aws s3 cp "$DATA_DIR/prepped/manifest.json" \
    "s3://$S3_BUCKET/$S3_PREFIX/$CAMPAIGN_ID/dataset_manifest.json" --only-show-errors
  log "done: s3://$S3_BUCKET/$S3_PREFIX/$CAMPAIGN_ID/"
fi

log "campaign complete: $CAMPAIGN_ID"
