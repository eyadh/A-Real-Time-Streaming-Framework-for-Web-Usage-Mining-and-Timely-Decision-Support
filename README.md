# RTBI testbed — Paper 1

Single-host streaming BI testbed: Kafka → Flink → River (HAT + ADWIN) → rule-based decisions,
instrumented for eight-stage latency decomposition. Produces the Paper 1 measurement campaign
and the Paper 2 handoff artifact.

## Dataset

RetailRocket `ecommerce-dataset` (`events.csv`: `timestamp, visitorid, event, itemid,
transactionid`). Kaggle requires authentication, so download it manually and place it at
`data/raw/events.csv`, or upload it to S3 for the Terraform path.

**Three things the dataset does not contain that your draft assumes.** All are derived in
`prep/prepare_retailrocket.py` and every one must be disclosed in the paper's data section:

| Draft assumes | Reality | What we do |
|---|---|---|
| `session_id` | absent | 30-minute inactivity timeout per `visitorid` |
| `url_category` (product/basket/checkout) | absent | `view→product`, `addtocart→basket`, `transaction→checkout` |
| `error` events → `error_cnt` | **RetailRocket has no error events** | `repeat_view_cnt` (re-viewing an item already seen in-session) as a documented friction *proxy* |

**Label and leakage.** `label_converts` = the session contains a transaction. Sessions are
**truncated at the first transaction**, so every retained window predicts a strictly future
event. `checkout_cnt` is therefore structurally zero and is excluded from `MODEL_FEATURES`
(it stays in the schema for production compatibility). Without truncation the label leaks
and your AUC is meaningless.

## Quick start

```bash
cp .env.example .env
make build
make prep           # data/raw/events.csv -> data/prepped/replay.parquet + manifest.json
make test           # in-process pipeline test, no Kafka (runs in the app image)
make smoke          # 1-minute containerised run (NOT reportable)
make latency        # the real campaign (Flink; needs the EC2 host, see AWS below)
```

Everything Python runs inside the images, never on the host python, so all stages share the
pinned versions in `requirements-*.txt`. The host needs only Docker, `make`, `jq` and bash
(macOS's bash 3.2 is fine).

**Running locally on a Mac (Docker Desktop).** Give the Docker VM at least 5 GB and 6 CPUs
(Settings → Resources) and set `KAFKA_HEAP=1G` in `.env`; the 2 GB default heap does not fit a
small VM and Kafka exits at start. `.env` is gitignored and not bundled, so EC2 keeps the
defaults. The Flink campaigns need ~7.6 GB of JVM heap alone and do not fit an 8 GB Mac: run
`smoke` and `test` locally, everything else on EC2. On Apple Silicon the Flink image compiles
`pemja` from source (no linux/aarch64 wheel); `docker/Dockerfile.flink` installs a JDK for that.

`docs/pipeline-map.html` diagrams both setups and where each stage is measured.

## Latency decomposition

All eight stages come from one `time.monotonic_ns()` source on one host, so there is **no
clock-skew term at all**. That is why single-host was chosen for latency; throughput and cost
come from the distributed configuration.

```
S1 ingest        t_ack         - t_gen           produce -> broker ack
S2 transport_in  t_seen        - t_ack           broker -> processor first touch
S3 structural    t_win_close   - t_seen          waiting for the window to close
S4 aggregate     t_feat_emit   - t_win_close     window function + serialization
S5 transport_ml  t_infer_start - t_feat_emit     features -> model (Kafka hop if external)
S6 inference     t_infer_done  - t_infer_start   predict + delayed-label train
S7 decide_emit   t_dec_emit    - t_infer_done    rule evaluation + produce
S8 transport_out t_collect     - t_dec_emit      decisions -> sink
```

`analyze.py` asserts that S1..S8 sum to `e2e_worst` and refuses to mark a run clean if they
do not. **S3 is a configuration artefact, not a system cost.** Report `processing_only`
(`e2e_worst - S3`) alongside end-to-end or a reviewer will correctly say you measured your
own window size.

The producer ack timestamp cannot live in the payload — the payload is serialized before the
send — so `producer/replay.py` writes a side ledger keyed on `event_id` and `analyze.py`
joins it. Join failures are counted, not silently dropped.

## Variants

- `--variant embedded` — River inside the Flink job (`EmbeddedInference`)
- `--variant external` — River as a separate service consuming `clickstream_features`

Both call the same `common/inference.py::infer_and_decide`, so the A/B isolates deployment
topology and nothing else. The OML service runs as a **single instance by design**: the model
is stateful and unpartitioned, and two replicas would give you two divergent models and a
meaningless drift signal.

## Processors

`processor/flink_job.py` is the real one and the only source of reportable numbers.
`processor/local_processor.py` is a pure-Python reference for CI; `run_campaign.sh` refuses
to pass `--reportable` for it and `aggregate.py` flags such runs. Both call the same
`common/windowing.py::compute_window`, so they cannot silently diverge.

Windows are **processing-time**, not event-time. With event-time windows, firing would be a
function of the replay compression factor and the resulting "latency" would be an artefact.
Put this justification in the methodology section; it will be asked about.

## AWS

```bash
make bundle
aws s3 cp /tmp/rtbi.tar.gz s3://web-usage-mining-paper/rtbi.tar.gz
aws s3 cp events.csv s3://web-usage-mining-paper/retailrocket/events.csv

cd terraform
terraform init
terraform plan -out=latency.tfplan \
  -var dataset_s3_uri=s3://web-usage-mining-paper/retailrocket/events.csv \
  -var dataset_bucket_arn=arn:aws:s3:::web-usage-mining-paper \
  -var repo_s3_uri=s3://web-usage-mining-paper/rtbi.tar.gz \
  -var campaign=latency
terraform apply latency.tfplan
```

**Is it done?** Run `make status` from `rtbi/`. It prints the host state (`running` while the
campaign works, `stopped` when it has finished or failed), the last boot-log lines from the EC2
console, and `paper1/status.json` once the campaign has ended (`rc` 0 = success). The console
log lags a few minutes behind the host.

`make bundle` packs the last commit (`git archive HEAD`), not the working tree: commit first,
then re-bundle and re-upload after every code change, or the host runs old code.

**Region.** Keep the bucket and the host in `us-east-1` (the default). Checked against the AWS
Price List in Oct 2026, `ap-south-1` is ~5% dearer for m7i.4xlarge and m7i.metal-24xl, equal for
c7i.12xlarge, and ~14% dearer for gp3; a bucket in another region also adds cross-region
transfer. Dedicated tenancy adds AWS's per-region dedicated fee (~$2/h) on top of the
instance price.

No inbound ports; access is via SSM Session Manager. An S3 gateway endpoint keeps result
uploads off the internet gateway, which both removes a data-processing charge from the cost
model and stops the upload competing with the experiment for network capacity. The host
stops (does not terminate) when the campaign finishes.

For reportable tail latency set `-var tenancy=dedicated`; for headline p99.9 figures use a
`.metal` instance type, where there is no hypervisor. `userdata.sh.tftpl` pins the cpufreq
governor to `performance`, stops `chronyd`, and writes `/opt/host_fingerprint.txt` — put that
fingerprint in the paper.

## Revision campaigns (Systems, first round)

Six campaigns answer the reviewers' measurement requests. Pass the name as `-var campaign=...`;
each is a function in `experiments/run_campaign.sh`, and its reports are in `results/ec2-<name>/`.

| Campaign | What it measures | Paper |
|---|---|---|
| `r2-lat` | latency grid with the window-close split (S3 structural, S3b callback queue) | Tables 5, 9; Fig. 2 |
| `r2-cap` | capacity, delay slope checked against sampled Kafka consumer lag | Table 6 |
| `r2-long` | 10 and 30 min runs near capacity; forced faults with decision reconciliation | Tables 6, 18 |
| `r2-scale` | brokers and Flink parallelism varied independently, with CPU use | Table 7 |
| `r2-state` | session state kept 60 s against 1,800 s: state size, checkpoint cost, latency | Table 15 |
| `r2-unf` | capacity on unfiltered traffic (`prep --keep-post-purchase`) | Table 6 |

Every run also writes `lag.csv` (`experiments/sampler.py`: topic end offsets, Flink pending
records, model-service backlog every 2 s) and `stats.csv` (container CPU and memory); per-event
runs write `results/reconcile.json` (`experiments/reconcile.py`: acknowledged events against
decision IDs, reporting missing, duplicate and late). Labels are released by observed signal
(purchase or session timeout, `common/inference.py::LabelBuffer`); `LABEL_RELEASE=positional`
restores the original fixed lag. Offline analyses: `paper1-streaming-framework/scripts/r2_timeliness.py`
(paired real-pace timeliness, Table 8), `r2_drift.py` (controlled drift, Table 12),
`realpace_eval.py --tag r2_realpace_unf` (Table 11) and `oml_compare.py` (block bootstrap,
Table 10). `revision_tables.py` builds the remaining tables from the run digests.

## Phase 2 handoff

`analyze.py --emit-phase2` writes `results/phase2/{features.parquet, manifest.json}`:
a deterministic, ordered, labelled feature stream that any River model can replay offline,
with **no dependency on Kafka, Flink, or any Paper 1 timing artefact**. Replay in
`stream_index` order; do not shuffle and do not re-split — the temporal ordering *is* the
experimental design.

## What was verified, and what was not

**Verified by execution:**
- `prepare_retailrocket.py` on a RetailRocket-schema fixture: sessionization, truncation, no
  post-transaction rows retained, constant per-session labels, monotonic replay order.
- Producer pacing: 2000 events/s target achieved to within 0.02% in dry-run.
- `infer_and_decide` over 4000 windows: HAT + ADWIN, delayed-label training, action mapping,
  timestamp monotonicity.
- Full in-process pipeline (`make test`): the eight stages reconstruct `e2e_worst` to a
  residual of 4.5×10⁻¹³ ms; zero join failures; zero negative stages; Phase 2 artifact ordered
  and leakage-free.
- `aggregate.py` across three repeats, including cross-repeat CV.
- `docker-compose.yml` parses and anchors expand; Terraform brace balance, reference
  resolution, variable coverage, and template-variable/bash-syntax separation in the userdata.
- Image builds: the app image, and the Flink image on both linux/arm64 (Apple Silicon) and
  linux/amd64 (EC2), with `pemja`, `pyflink` and `build_model()` importing and training inside.
- `make prep` on the full RetailRocket file (sha256 `02c0e553…`): 380,681 sessions retained.
- `make smoke` end to end on Docker Desktop: Kafka, local processor, external OML, collector,
  analyze and aggregate; zero join failures; S1–S8 reconstruct `e2e_worst`.
- `terraform plan` in `us-east-1`: 18 resources to add, none changed or destroyed.

**Not verified:**
- `processor/flink_job.py` has never executed. PyFlink's `ProcessWindowFunction` with
  `output_type=Types.STRING()` is the fiddliest part of this codebase. The Flink campaigns do
  not fit an 8 GB Mac, so its first run will be on EC2: **watch the first `latency` run's
  bootstrap log before leaving the campaign unattended.**
- `flink-sql-connector-kafka-3.3.0-1.20.jar` was confirmed present on Maven Central
  (5,587,110 bytes, 2024-10-15); note that the Flink 1.20 connector docs page is stale and
  claims no 1.20 connector exists. Set `KAFKA_CONNECTOR_SHA256` once you have pulled it.
- `terraform apply`.

**Bugs found and fixed:**
- River's `ADWIN.n_detections` never increments (verified empirically on 0.26.1 and again on
  the pinned 0.21.2 — `drift_detected` fires while `n_detections` stays 0). Using it would have
  given you a column of zeros. `common/inference.py` maintains its own `DriftCounter`.
- River is pinned to **0.21.2** in both images (cite this version in the paper). 0.26.1 needs
  numpy ≥ 2.2.5 and Python ≥ 3.11, but the PyFlink 1.20 image is Python 3.10 and apache-beam
  caps numpy below 1.25. One version in both images keeps the model identical across the
  embedded/external A/B.
- The producer stamped `t_ack_ns` late. The ack is stamped in librdkafka's delivery callback,
  which only runs inside `poll()`, and the producer polled once per 1024 messages: acks were
  up to ~2 s late at 500 ev/s (~10 s at 100 ev/s), inflating S1 and driving S2 negative, so
  `analyze.py` discarded nearly every record. It now polls on every send and waits inside
  `poll()` instead of `sleep()`. Smoke S1 p50 went from ~1 s to ~6 ms.

**S2 tolerance (methods section).** S2 (`t_seen - t_ack`) can come out a few microseconds
negative, because the broker answers the producer's ack and the consumer's fetch at about the
same moment. Within 1 ms, `analyze.py` moves the S1/S2 boundary to `t_seen` (S2 = 0, S1 absorbs
the gap), so the stage sum and e2e are unchanged; larger gaps are still dropped as insane. Each
report counts these as `s2_clamped_records`; report that number next to S1/S2. In the smoke run
this kept 4,335 of ~4,440 post-warmup records instead of 2,161.

## Known risks

1. **Class imbalance.** ~22k transactions across ~1.4M visitors. Prequential AUC on a rare
   positive is noisy; report it with the positive rate beside it, always.
2. **`basket_cnt` is a strong predictor**, not a leak — roughly a third of RetailRocket
   add-to-carts convert. Say so explicitly before a reviewer assumes otherwise.
3. **The `repeat_view_cnt` friction proxy is the weakest construct here.** It is a stand-in
   for an `error_cnt` the dataset cannot supply. Do not describe it as an error signal.
4. **`risk_friction` is an observed rate, not an estimated probability**, despite what the
   draft's Table 7 says. Paper 3 replaces it with a learned estimator.
5. **CM Index weights are a stated design choice**, not an empirical result. Paper 1 defines
   it; Paper 3 validates it. Do not claim more in Paper 1.
