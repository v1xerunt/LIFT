# LIFT: long-term inference from trials

Code for the article *Forecasting the long-term survival benefit of cancer drugs from immature trial data*.

LIFT forecasts the long-term overall survival of both arms of a randomized trial from the data available at an early data cut. A simulator of two-arm trials encodes how cancer survival curves behave (prognostic subgroups, cured fractions, delayed or waning treatment effects, background mortality of survivors). A transformer is trained on millions of simulated trials to map the monthly life tables of both arms to a joint predictive distribution of their excess hazard, and the hazard of the age- and sex-matched population is added to give survival. The trained network is applied unchanged to real trials and needs no trial-specific model selection. At forecast, the simulator hyperparameters are supplied as draws from a prior that uses only the data available at the cut: five are drawn from their training hyperpriors and the central hazard ratio is drawn around the Cox hazard ratio of the input data (log-scale standard deviation 0.16, truncated to 0.45-1.05). Set `LIFT_PRIOR=unif` to withhold the hyperparameters instead (`src/eb.py`).

The repository also contains the pipeline that reconstructs individual patient data from published Kaplan-Meier curves, the comparator methods, and every analysis reported in the article.

## Web application

LIFT can be used without installation at https://argoshare.is.ed.ac.uk/lift-survival/. It takes one row per patient (time, event, arm) and returns the forecast survival curves, landmark survival and gain in restricted mean survival time next to standard parametric and spline models.

## Data

The reconstructed data, the NICE sampling frame, the extracted appraisal predictions and all analysis outputs are available on Zenodo: https://doi.org/10.5281/zenodo.24450183. Unzip `LIFT_data.zip` at the root of this repository. It creates `data/` and `results/` in the layout the code expects.

The trained model is in `LIFT_model_weights.zip` in the same record, with a model card. Copy `main_syn_v4/model.pt` to `runs/syn_v4/model.pt` to run the forecasts without retraining.

## Repository layout

| Path | Contents |
|---|---|
| `src/sim.py` | Simulator of two-arm oncology trials and the hyperprior |
| `src/model.py` | Transformer encoder, generator of excess hazards, scoring-rule loss |
| `src/train_syn.py` | Training on simulated trials |
| `src/realdata.py` | Life tables, background mortality (UK life tables) and model inputs for real trials |
| `src/run_real.py` | Forecast tests (earlier data cut as input, later data cut as truth) for LIFT and the comparators |
| `src/eb.py`, `src/evaluate.py` | Model loading, sampling and evaluation helpers |
| `src/build_e2.py`, `src/run_e2.py`, `src/run_lt_trunc.py` | Benchmarks on historical trials and artificially truncated long-term curves |
| `src/impact.py`, `src/stats_cluster.py`, `src/decisive.py`, `src/maturity.py`, `src/robustness_final.py` | Decision metrics, trial-clustered inference, equivalent follow-up, data maturity, sensitivity analyses |
| `src/landmark_e3.py` | Arm-level landmark survival forecasts |
| `src/mechanisms.py`, `src/country_bg.py` | Hazard ratios over time, waning and crossover, standardized mortality ratios, country-specific background mortality |
| `src/nice_landmarks.py`, `src/e6b_diagnostics.py` | Scoring of survival predictions in NICE appraisals |
| `src/crosscut.py`, `src/qc_facts.py`, `src/double_read.py` | Consistency of data cuts and quality control of the reconstructed data |
| `scripts/digitize/` | Reconstruction of individual patient data from published figures (panel detection, curve extraction, risk tables, Guyot algorithm, checks against published statistics) |
| `scripts/nice/` | Census of NICE appraisals, identification of pivotal trials and data cuts, extraction of appraisal predictions |
| `scripts/baselines.R`, `scripts/survextrap_bl.R`, `scripts/pfn_baseline.py` | Comparators (flexsurv parametric models, Royston-Parmar and relative-survival splines, cure models, survextrap, SurvivalPFN) |
| `scripts/joint_bl.R`, `scripts/joint_flex.R`, `scripts/pfn_joint.py` | Comparators fitted to both arms jointly with treatment as a covariate (survextrap, all flexsurv families, SurvivalPFN) |
| `scripts/survextrap_bl_S.R`, `src/sx_landmark.py` | survextrap survival curves for arm-level landmarks |
| `src/joint_eval.py` | Separate versus joint comparators, gain and arm-level errors on the common set of forecast tests |
| `src/disease_map.py`, `src/disease_eval.py`, `src/finetune_disease.py` | Forecast accuracy by tumour type, and three ways of supplying the tumour type to LIFT |
| `src/stage_eval.py` | Forecast error and standardized mortality ratios by disease stage |
| `src/extrapolated_segment.py`, `src/eval_common.py` | Error on the part of the gain after the input data cut, and at the data cut available at the first appraisal |
| `src/calibration.py`, `src/sim_trials.py` | Interval coverage on simulated and real trials |
| `scripts/*_chain.sh` | End-to-end pipelines |
| `figures/` | Scripts that draw the figures of the article |

## Installation

Python 3.10 or later with a CUDA-capable GPU for training:

```bash
pip install -r requirements.txt
```

The comparators need R 4.3 or later with `flexsurv`, `flexsurvcure`, `survextrap` and `kmdata` (`Rscript scripts/install_r.R`). SurvivalPFN is loaded from its public release (https://github.com/shi-ang/SurvivalPFN).

## Usage

Train LIFT on simulated trials (40,000 steps of 256 trials):

```bash
python src/train_syn.py --v2 --marg_w 1.0 --out runs/syn_v4
```

Run the forecast tests and all downstream analyses with the trained model at `runs/syn_v4/model.pt`:

```bash
bash scripts/baseline_chain.sh      # comparators (R and SurvivalPFN)
bash scripts/final_chain.sh         # LIFT forecasts, data-cut consistency, long-term analyses, decision metrics
```

Jointly fitted comparators and arm-level survextrap (inputs written by `run_real.py` to `data/proc/r_in/real`):

```bash
Rscript scripts/joint_bl.R        data/proc/r_in/real results/joint_real      <ncores>
Rscript scripts/joint_flex.R      data/proc/r_in/real results/joint_flex_real <ncores>
Rscript scripts/survextrap_bl_S.R data/proc/r_in/real results/sx_real_s       <ncores>
python scripts/pfn_joint.py       data/proc/r_in/real results/pfn_joint_real
python src/joint_eval.py
python src/sx_landmark.py
```

Accuracy by tumour type and the experiments that supply it (GPU, after the steps above):

```bash
E2_DEMO=1 python src/disease_eval.py
E2_DEMO=1 python src/finetune_disease.py
```

`scripts/downstream_chain.sh` reruns only the analyses from saved forecasts. The raw comparator outputs are included in the Zenodo archive, so the analyses can be reproduced without R. Set `PY` to choose the Python interpreter used by the shell pipelines.

Reconstruction from figures (`scripts/data_chain.sh`) requires the source publications, which are not redistributed for copyright reasons. Figure reading uses a vision-language model served through an OpenAI-compatible endpoint (`VLM_URL`).

## Citation

If you use this code or data, please cite the article and the Zenodo record (https://doi.org/10.5281/zenodo.24450183).

## Licence

Code is released under the MIT licence. Data are released under CC BY 4.0.
