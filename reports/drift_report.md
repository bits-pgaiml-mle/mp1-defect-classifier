# Drift Simulation & Retraining Design

**Project:** mp1-defect-classifier (Flavor B)
**Aligned with:** Taxila M2/M5 patterns (feature contract + distribution monitoring)

## Scenario

Simulated lighting shift by darkening production images (`augment=dark`).

## Feature PSI (baseline vs darkened)

| Feature | PSI | Signal |
|---------|-----|--------|
| mean_intensity | 11.5129 | HIGH |
| std_intensity | 6.9672 | HIGH |
| min_intensity | 6.9078 | HIGH |
| max_intensity | 0.0000 | OK |
| dark_pixel_ratio | 0.0845 | OK |
| edge_strength | 11.5129 | HIGH |

## Retraining trigger

- Retrain when >=2 features have PSI >= 0.20 **or** rolling accuracy < 0.85.
- Require at least 100 reviewed labels before automatic retrain.
- Features currently above watch/high: mean_intensity, std_intensity, min_intensity, edge_strength

## Decision

Lighting/angle changes are expected on the line; monitoring uses the same shared `features/image_features.py` extraction used by training and serving to avoid train-serve skew.
