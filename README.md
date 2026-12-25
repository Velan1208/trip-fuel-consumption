# Trip Fuel Consumption of Petrol Cars

**Live dashboard:** https://trip-fuel-consumption-ksrpfbtbqlpvdhxbcuxjd9.streamlit.app/

## Problem
Petrol use changes a lot between trips. This project predicts fuel use per trip and finds the factors linked to higher use.

## Data
[Vehicle Energy Dataset (VED)](https://github.com/gsoh/VED), petrol cars only: 16494 trips from 249 cars.

## Method
Fuel is taken from the reported rate or estimated from engine air flow. Each trip becomes one row. Linear regression and LightGBM are tested on cars not used in training (GroupKFold). SHAP ranks the factors.

## Results
| Model | MAE (L/100 km) | R2 |
|---|---|---|
| Linear regression | 1.54 | 0.64 |
| LightGBM | 1.36 | 0.73 |

## Fuel-saving tips
- Avoid heavy traffic, accelerate gently, brake early and switch off the engine during long waits.

## Limitations
- One US city, so results may not apply to Indian traffic, weather or vehicles.
- No air conditioning data for petrol cars.
- Temperature is missing for many trips.
- Trip starts and ends were trimmed for privacy.
- Fuel use is mostly estimated, not measured.
