# Electrochemical Residual Diagnostics for Online Early Lithium Plating Detection

Code and preprocessed charging features for *Electrochemical residual diagnostics for online early lithium plating detection in fast-charging batteries*.

Raw two-electrode cycling records are publicly available from Wang et al. (*Nature Communications* 2024, Zenodo: https://doi.org/10.5281/zenodo.10963339). The evaluated cohort comprises 22 commercial 2.0 Ah LiNi0.5Co0.2Mn0.3O2/graphite cells cycled between 2.5 and 4.2 V at 3C (14 cells, `3C-01` to `3C-14`) and 2C (8 cells, `2C-01` to `2C-08`), totaling 5,437 post-activation fast-charging cycles.
`3C_battery-8` was omitted because it deviated markedly from the preliminary regression trend between early-CV rebound charge and full-life capacity-fade rate. Cell IDs follow the raw file order within each batch: `3C-01` to `3C-07` are `3C_battery-1` to `3C_battery-7`, `3C-08` to `3C-14` are `3C_battery-9` to `3C_battery-15`, and `2C-01` to `2C-08` are `2C_battery-1` to `2C_battery-8`.

## Repository structure

- `data/ncm523_22cells.npz`: Preprocessed features and onset cycles for the 22 cells.
- `checkpoints/autoencoder.pt`: 22-fold leave-one-cell-out weights for the unsupervised 1D convolutional autoencoder.
- `checkpoints/supervised_cnn.pt`: 22-fold leave-one-cell-out weights for the supervised 1D convolutional neural network.
- `preprocess.py`: Extracts discretized single-charge CC-CV features and offline onset cycles from the public raw `.mat` files.
- `models.py`: Implements closed-form in-cycle self-referencing and the four comparative methods (unreferenced baseline, high-voltage ICA, 1D autoencoder, and supervised 1D CNN).
- `main.py`: Runs cross-validation and partial-charging evaluations.


