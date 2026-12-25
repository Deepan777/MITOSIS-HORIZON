#!/usr/bin/env bash
# Cluster of the live test: 3 x e2-standard-2 + 1 x e2-medium = 8 vCPU.
# On-demand, not Spot: a preemption in the middle of a paired run would spoil the pair.
set -euo pipefail
P=${PROJECT:?set PROJECT}; Z=us-central1-a; C=array-r1
gcloud container clusters create "$C" --project "$P" --zone "$Z" --quiet \
  --num-nodes 1 --machine-type e2-medium --disk-type pd-balanced --disk-size 30 \
  --logging=NONE --monitoring=NONE --no-enable-managed-prometheus \
  --node-labels=role=system
gcloud container node-pools create workers --cluster "$C" --project "$P" --zone "$Z" --quiet \
  --num-nodes 3 --machine-type e2-standard-2 --disk-type pd-balanced --disk-size 30 \
  --node-labels=role=worker --node-taints=role=worker:NoSchedule
gcloud compute instances list --project "$P" --format="table(name,machineType.basename(),status)"
