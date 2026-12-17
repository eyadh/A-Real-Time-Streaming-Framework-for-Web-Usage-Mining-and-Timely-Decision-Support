variable "region" {
  type        = string
  default     = "us-east-1"
  description = "Keep every run in one region; cross-region price differences would confound the cost model."
}

variable "campaign" {
  type        = string
  default     = "latency"
  description = "latency | ceiling | failure | smoke | paper2 (offline learner sweep, no Flink) | session | capacity-embedded | capacity-external | cluster | rev-a | rev-b"
  validation {
    condition = contains(["latency", "ceiling", "failure", "smoke", "paper2", "session",
    "capacity-embedded", "capacity-external", "cluster", "ckpt-check", "latency-redo", "rev-a", "rev-b", "topup-a", "topup-b",
    "r2-lat", "r2-cap", "r2-scale", "r2-state", "r2-long", "r2-unf"], var.campaign)
    error_message = "campaign must be one of: latency, ceiling, failure, smoke, paper2, session, capacity-embedded, capacity-external, cluster, rev-a, rev-b."
  }
}

variable "paper2_data_s3_prefix" {
  type        = string
  default     = ""
  description = "s3://bucket/prefix/ holding prepped_rees46/{replay,session_labels}.parquet + manifest.json for the paper2 campaign. Must be inside dataset_bucket_arn (that is the only bucket the host may read)."
}

variable "instance_type" {
  type    = string
  default = "m7i.4xlarge"
  # m7i.4xlarge  (16 vCPU, 64 GiB) - adequate for the latency sweep up to ~20k events/s.
  # c7i.12xlarge (48 vCPU)         - needed for the throughput ceiling campaign.
  # m7i.metal-24xl                 - no hypervisor; use for the headline p99.9 figures.
}

variable "tenancy" {
  type    = string
  default = "default"
  # Set to "dedicated" for reportable tail-latency runs. Costs more; removes noisy neighbours.
  validation {
    condition     = contains(["default", "dedicated"], var.tenancy)
    error_message = "tenancy must be default or dedicated."
  }
}

variable "root_volume_gb" {
  type    = number
  default = 300
}

variable "dataset_s3_uri" {
  type        = string
  description = "s3://bucket/key of RetailRocket events.csv. Kaggle needs auth, so upload it yourself first."
}

variable "dataset_bucket_arn" {
  type        = string
  description = "ARN of the bucket holding events.csv (read access is scoped to this bucket only)."
}

variable "repo_s3_uri" {
  type        = string
  description = "s3://bucket/key of the testbed tarball (make bundle). Avoids baking creds for a git host."
}

variable "repeats" {
  type    = number
  default = 3
  validation {
    condition     = var.repeats >= 3
    error_message = "Fewer than 3 repeats cannot support a variance claim."
  }
}

variable "max_sessions" {
  type        = number
  default     = 0
  description = "0 = full dataset. Any other value produces non-reportable runs."
}

variable "auto_shutdown" {
  type        = bool
  default     = true
  description = "Stop (not terminate) the instance after the campaign so results and logs survive."
}

variable "force_destroy_results" {
  type    = bool
  default = false
}
