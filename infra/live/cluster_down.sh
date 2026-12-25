#!/usr/bin/env bash
# Deletes the live test cluster and its machines, then lists anything left behind.
set -euo pipefail
P=${PROJECT:?set PROJECT}; Z=us-central1-a
gcloud container clusters delete array-r1 --project "$P" --zone "$Z" --quiet
gcloud compute instances list --project "$P"; gcloud compute disks list --project "$P"
