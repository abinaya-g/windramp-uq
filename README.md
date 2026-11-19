# WindRamp-UQ

Code for the manuscript "WindRamp-UQ: Multi-Horizon Wind-Power Forecasting and a Conformal Coverage Audit of Ramp Events on Two UK Wind Farms".

`WindRamp_UQ_Q1_FINAL_v2_GRIDGUARD_STYLE.ipynb` contains the full pipeline: data loading, feature engineering, the six-learner ensemble, drift-gated adaptation, the ramp classifier, Mondrian conformal calibration, the Penmanshiel zero-shot transfer and the robustness and SHAP analyses.

## Data

The notebook uses the public 10-minute SCADA records (CC BY 4.0) from Zenodo:

- Kelmarsh wind farm data: https://doi.org/10.5281/zenodo.16807551
- Penmanshiel wind farm data: https://doi.org/10.5281/zenodo.16807304

The data are not included in this repository.

## Usage

Open the notebook in Google Colab or Jupyter and run the cells in order.

## License

MIT. See [LICENSE](LICENSE).
