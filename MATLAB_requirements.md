# MATLAB Requirements

## MATLAB Version

| Requirement | Minimum | Recommended | Notes |
|---|---|---|---|
| MATLAB | R2021a | R2022b or later | `fitrnet()` requires R2021a+; earlier versions fall back to `feedforwardnet` |

## Required Toolboxes

| Toolbox | Required by | Functions used |
|---|---|---|
| Statistics and Machine Learning Toolbox | All phases | `lasso`, `fitlm`, `stepwisefit`, `TreeBagger`, `fitrensemble`, `fitrsvm`, `knnsearch`, `cvpartition`, `crossvalind`, `tcdf`, `fcdf` |
| Deep Learning Toolbox | Phase 3 (Neural Network model only) | `fitrnet` (R2021a+) or `feedforwardnet` (fallback) |

## Checking Your Installation

```matlab
% Check MATLAB version
ver

% Check required toolboxes are installed
license('test', 'Statistics_Toolbox')    % Returns 1 if available
license('test', 'Neural_Network_Toolbox') % Returns 1 if available

% Check key functions exist
which lasso        % Should return path to Statistics toolbox
which TreeBagger   % Should return path to Statistics toolbox
which fitrnet      % Available in R2021a+ with Deep Learning Toolbox
```

## Toolbox-Free Fallback

If the Deep Learning Toolbox is **not** available, the Neural Network model (Model 15) in `Perovskite_BlackBox_Phase3.m` automatically falls back to `feedforwardnet` from the older Neural Network Toolbox, or to an OLS linear model if neither is available. The fallback is handled gracefully with a printed warning and does not affect the other 15 models.

## File Path Configuration

Before running Phase 1, update the data file path in `Perovskite_WhiteBox_Final.m`:

```matlab
% Line ~55 in Perovskite_WhiteBox_Final.m
filepath = 'YOUR_PATH_HERE/data/DataFull.xlsx';
```

All subsequent scripts load from `.mat` workspaces saved in the working directory and do not need the Excel path updated separately.

## Working Directory

Set MATLAB's working directory to the repository root before running any script:

```matlab
cd('PATH_TO_REPO/perovskite-el-iv-prediction')
addpath(genpath('.'))  % Add all subdirectories to path
```

## Memory Requirements

| Script | Approximate peak RAM | Notes |
|---|---|---|
| Phase 1 | ~500 MB | 800 bootstrap resamples |
| Phase 2 | ~300 MB | Polynomial feature matrix (135 terms) |
| Phase 3 | ~1–2 GB | SVM and GBT grid search |
| Phase 4 | ~500 MB | Figure rendering |
| CV Patch (V5) | ~1–2 GB | 320 model re-fits (16 × 4 × 5 folds) |

Minimum 8 GB RAM recommended. 16 GB recommended for comfortable execution of Phase 3 and the CV patch simultaneously.
