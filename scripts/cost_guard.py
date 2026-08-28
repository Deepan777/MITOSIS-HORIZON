#!/usr/bin/env python3
"""Hard budget guard -- CLAUDE.md golden rule 4: run before ANY experiment
that touches GCP. Queries actual month-to-date spend via the Cloud Billing
API and exits non-zero above 80% of the cap, so a `make` target chained with
`&&` genuinely stops rather than merely warning.

Usage:
    python3 scripts/cost_guard.py --project-id mitosis-xxxxx --cap 5000 --currency INR

CURRENCY: the BigQuery billing export reports `cost` in the BILLING ACCOUNT's
own currency, not USD. This account is INR-denominated (Rs.5,000 ~ US$57), so
the cap is given in INR and compared against INR. No exchange rate is applied
anywhere -- an assumed FX rate is exactly the kind of plausible-looking number
CLAUDE.md rule 6 forbids. The guard verifies the export's own `currency`
column matches --currency and ABORTS on any mismatch rather than converting.

Exit codes: 0 = under 80% of cap, proceed.  1 = at/above 80%, ABORT.
            2 = could not determine spend (treat as ABORT, not as "assume ok").
"""
from __future__ import annotations

import argparse
import datetime
import sys


def get_month_to_date_spend(project_id: str, expected_currency: str) -> float:
    """Real implementation: BigQuery billing export is the reliable source
    (the Cloud Billing API's own cost endpoints are limited/delayed for
    small accounts). This function expects a billing export dataset named
    `billing_export` in the project, per the standard GCP setup:
    https://cloud.google.com/billing/docs/how-to/export-data-bigquery-setup

    Raises RuntimeError if the export isn't configured -- callers MUST treat
    that as "cannot verify, abort", never as "assume zero spend".
    """
    from google.cloud import bigquery  # deferred import: keep this script importable without the dep for --dry-run

    client = bigquery.Client(project=project_id)
    today = datetime.date.today()
    month_start = today.replace(day=1)
    # BigQuery billing export is configured per BILLING ACCOUNT, not per
    # project, so this dataset contains rows for every project on the account.
    # Without the project.id filter this SUM would charge other projects'
    # spend against MITOSIS's $57 cap and abort runs that cost nothing --
    # or, worse, hide MITOSIS spend behind a cap someone else's project ate.
    #
    # `cost` here is gross, before credits. That deliberately OVER-counts
    # relative to what the budget alert sees (budgets net out credits by
    # default), which is the safe direction for a hard stop.
    query = """
        SELECT SUM(cost) as total_cost, ANY_VALUE(currency) as currency
        FROM `{project}.billing_export.gcp_billing_export_v1_*`
        WHERE _PARTITIONTIME >= TIMESTAMP(@month_start)
          AND project.id = @project_id
    """.format(project=project_id)
    job = client.query(
        query,
        job_config=bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("month_start", "DATE", month_start),
                bigquery.ScalarQueryParameter("project_id", "STRING", project_id),
            ]
        ),
    )
    row = list(job.result())
    if not row or row[0]["total_cost"] is None:
        raise RuntimeError(
            "billing export query returned no rows -- billing export may not be "
            "configured yet. See: https://cloud.google.com/billing/docs/how-to/export-data-bigquery-setup"
        )
    actual_currency = row[0]["currency"]
    if actual_currency != expected_currency:
        # Comparing a number in one currency against a cap in another is how a
        # budget guard silently stops guarding. Abort instead of converting.
        raise RuntimeError(
            f"billing export is denominated in {actual_currency} but the cap was given "
            f"in {expected_currency}. Re-run with --currency {actual_currency} and a cap "
            f"expressed in {actual_currency}; this script never applies an exchange rate."
        )
    return float(row[0]["total_cost"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-id", required=True)
    ap.add_argument("--cap", "--cap-usd", type=float, default=5000.0, dest="cap",
                     help="Spend cap in --currency units. --cap-usd is kept as a "
                          "backwards-compatible alias; it does NOT mean the value is USD.")
    ap.add_argument("--currency", default="INR",
                     help="Billing account currency. Check with: "
                          "gcloud billing accounts describe <ID> --format='value(currencyCode)'")
    ap.add_argument("--threshold-fraction", type=float, default=0.80)
    ap.add_argument("--dry-run", action="store_true",
                     help="Skip the real billing query; for testing this script's control flow only. "
                          "NEVER pass this flag from a real `make` target.")
    ap.add_argument("--dry-run-spend", type=float, default=0.0)
    args = ap.parse_args()

    threshold = args.cap * args.threshold_fraction

    if args.dry_run:
        spend = args.dry_run_spend
    else:
        try:
            spend = get_month_to_date_spend(args.project_id, args.currency)
        except Exception as e:  # noqa: BLE001 -- deliberately broad: ANY failure to verify must abort
            print(f"COST GUARD: could not determine spend ({e}). ABORTING as a precaution.", file=sys.stderr)
            return 2

    pct = 100 * spend / args.cap if args.cap > 0 else 100.0
    print(f"COST GUARD: month-to-date spend {spend:.2f} / {args.cap:.2f} {args.currency} cap ({pct:.1f}%)")

    if spend >= threshold:
        print(f"COST GUARD: spend >= {args.threshold_fraction:.0%} of cap. ABORTING.", file=sys.stderr)
        return 1

    print("COST GUARD: under threshold, proceeding.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
