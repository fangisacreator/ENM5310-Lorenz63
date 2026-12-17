# When Does History Matter?

**Context Length and Attention in Lorenz-63 Forecasting under Full and Partial Observation**

Fang Xu · ENM 5310 · Fall 2026

How much does a Transformer gain from history when a sensor measures only one coordinate of a chaotic system? This project compares full observations of $(x,y,z)$ with observations of $x$ alone. It separates one-step accuracy, dependence on learned attention and stability when forecasts are fed back as inputs.

## Inspect the results

- [Context-length results](08_all_contexts.csv) give one-step and pooled forecast errors for every model and window. The columns `one` and `pooled` report mean RMSE on $x$ in its original units. The suffix `_sd` denotes variation across seeds.
- [Attention interventions](07_ablation_summary.csv) compare frozen models on 2,048 shared test targets.
- [Validation-selected models](08_validation_selected.csv) use one-step validation error on $x$ to choose the window length within each model family.

With only $x$ observed, increasing the window from one to two observations reduced one-step Transformer RMSE from 0.43414 to 0.02564. The corresponding pooled RMSE fell from 11.616 to 11.559. The MLP had lower mean pooled error than the Transformer in nine of ten matched comparisons.

## Run the experiments in Google Colab

1. Open each notebook below in numerical order. In Colab, use **File → Open notebook → GitHub** with the repository URL if your account can access it. Alternatively, download the repository ZIP, extract it and use **Upload** to open each notebook.
2. Use a Python 3 runtime. Select a GPU for notebook 05. A GPU also speeds up 03, 04, 06 and 07. CPU is sufficient for 01, 02 and 08.
3. Run all cells from the top in each notebook. Authorize the Drive mount with the same Google account throughout. Start with an empty project directory for an independent reproduction. Back up any existing runs before reusing that path.
4. Notebook 01 creates `/content/drive/MyDrive/ENM5310_Final_Project`. Subsequent notebooks read files from that directory. Wait until each notebook finishes its checks and exports before starting the next. No external dataset is required.
5. If training disconnects, reconnect Drive and rerun notebook 05 from the top. It reuses completed runs. Keep the pilot source and checkpoints in place for the later verification steps.

The notebooks use NumPy, pandas, SciPy, Matplotlib, seaborn, statsmodels, scikit-learn, threadpoolctl, IPython and PyTorch in Colab. They use Colab's Drive integration. A local Jupyter setup would require changing the mount cells and project paths.

## Notebook guide

| Notebook | Purpose |
| --- | --- |
| [01_Data_Generation_and_EDA.ipynb](01_Data_Generation_and_EDA.ipynb) | Simulate Lorenz-63, inspect the training segment and check hidden-state reconstruction. |
| [02_Data_Preprocessing.ipynb](02_Data_Preprocessing.ipynb) | Split the trajectory, fit training-only scaling and align the targets across context lengths. |
| [03_Baseline_Models.ipynb](03_Baseline_Models.ipynb) | Fit persistence, multilayer perceptron (MLP) and echo state network (ESN) baselines. |
| [04_Transformer_Pilot.ipynb](04_Transformer_Pilot.ipynb) | Run architecture checks and a pilot fit. Export `src/transformer_04.py` for later notebooks. |
| [05_Transformer_Experiments.ipynb](05_Transformer_Experiments.ipynb) | Train 50 fresh Transformers with five seeds, two observation modes and five context lengths. |
| [06_Autoregressive_Rollouts.ipynb](06_Autoregressive_Rollouts.ipynb) | Generate 500-step forecasts from 20 test origins without further observations. |
| [07_Attention_and_Ablation.ipynb](07_Attention_and_Ablation.ipynb) | Replace learned attention with fixed, uniform and self-only weights in frozen models. |
| [08_Baseline_Rollouts_and_Final_Analysis.ipynb](08_Baseline_Rollouts_and_Final_Analysis.ipynb) | Roll out the baselines and compare models at matched and validation-selected window lengths. |

## Reproduction checks

- Integrate with RK4 at $\Delta t=0.01$ and discard 5,000 initial states. The retained array has shape `(100000, 3)`.
- The chronological split contains 70,000 training, 15,000 validation and 15,000 test states. All five lengths (1, 2, 8, 32, 64) share 69,936 training targets and 14,936 targets in each evaluation split.
- The training seeds are 42, 123, 2026, 3407 and 5310. The pilot weights are excluded from formal training. Numerical differences can arise across hardware and software versions.
- For each seed, pooled RMSE takes the square root after averaging squared errors over 20 origins and 500 leads. Average those RMSEs across seeds. The origins use one shared trajectory, so the seed standard deviation measures training variability.
- Compare the new files in `results/tables/` on Drive with the archived CSVs in this repository. The notebooks also write data, configurations, model checkpoints and figures to Drive. These generated files are separate from the repository. Notebook outputs are cleared in the distributed copies.
