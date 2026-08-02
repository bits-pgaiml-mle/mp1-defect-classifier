# Drift Simulation & Retraining Design

**Project:** mp1-defect-classifier (Flavor B)  
**Module:** M5 — Monitoring, Drift & Retraining  
**Status:** Placeholder — fill after Week 4

## Drift scenarios to simulate

1. Lighting shift (darker / brighter images)
2. Angle / crop variation
3. New surface texture variant

## Retraining trigger (draft)

Retrain when rolling accuracy falls below `configs/config.yaml -> monitoring.accuracy_retrain_threshold` with at least N=100 reviewed labels.
