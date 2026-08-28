# Service map -- the ONLY GCP services this project may use

Any resource outside this list requires stopping and asking the human first
(CLAUDE.md "Stop and ask" section).

| Service | Scope | Why |
|---|---|---|
| GKE Standard, zonal | exactly 1 cluster, `us-central1-a` | covered by $74.40/mo credit |
| Compute Engine (via GKE node pools) | Spot only, autoscale 0->N | see docs/cost_model.md |
| Cloud Storage | 1 bucket, `us-central1`, single-region, versioned | free tier + same-region egress; also holds Terraform state under `terraform/`, a prefix the 60-day lifecycle rule deliberately excludes |
| BigQuery | 2 datasets, `us-central1`: `mitosis` (STF corpus) + `billing_export` | STF corpus + the billing export `cost_guard.py` reads; free tier covers both |
| Artifact Registry | 1 repo, `us-central1`, keep-latest-2 cleanup | free tier + bounded growth |
| Cloud Build | default | free tier covers all image builds |
| Cloud Billing Budgets API | 1 budget, 5 thresholds | human-facing early warning |
| IAM (default service accounts only) | no custom SAs beyond what GKE/Terraform need | avoid scope creep |
| Cloud Shell | terraform/kubectl host, operated over `gcloud cloud-shell ssh` | free, no billable resource, keeps the operator's laptop free of project dependencies (approved 2026-08-19) |
| Cloud Monitoring notification channel | 1 email channel, for the budget alert only | required by the budget module; free. NOT custom metrics ingestion, which remains disallowed below |

Explicitly NOT allowed without asking first: Cloud SQL (no free tier -- use
in-cluster Postgres per M4), Vertex AI endpoints, any regional/multi-region
GKE cluster, any resource outside `us-central1`, GPU quota increases, Cloud
Monitoring custom metrics ingestion (use in-cluster Prometheus/Grafana
instead), Cloud NAT / dedicated external IPs beyond GKE defaults.
