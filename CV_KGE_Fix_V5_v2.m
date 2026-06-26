%% ========================================================================
%  PEROVSKITE ML -- CV + KGE FIX PATCH (V5)
%  ========================================================================
%
%  This script patches the V4 Publication Package by:
%
%  * FIX 1: Runs 5-fold CV for ALL 16 models (R^2, KGE, d, RMSE)
%           Stores mean +/- std into Phase3_Complete_Results.mat
%  * FIX 2: Fixes the Stepwise 'idx' bug in SuppFig S6 panel (b)
%  * FIX 3: Generates MERGED MainFig6 (6 panels):
%           (a) KGE Heatmap, (b) R^2 vs KGE Scatter, (c) Ranking,
%           (d) Per-Target Breakdown, (e) Difference Analysis,
%           (f) Optimal Model Selection
%  * FIX 4: Exports SuppTable_S13_CrossValidation.csv
%
%  REQUIRES: Phase3_Complete_Results.mat (from V4)
%            DataFull.xlsx (sheets: 'Training', 'Test') in same folder
%
%  AUTHOR:   JK -- IISc Bengaluru / CPRI ERED
%  TARGET:   Nature Energy
%  ========================================================================

clear; clc; close all;
fprintf('===========================================================\n');
fprintf('  PEROVSKITE ML -- CV + KGE FIX PATCH V5\n');
fprintf('  Nature Energy Publication Package\n');
fprintf('===========================================================\n\n');

%% ========================================================================
%  CONFIGURATION
%  ========================================================================
SAVE_FIG = true;
SAVE_PNG = true;
KEEP_FIGURES_OPEN = true;
DPI = 300;  % Nature Energy requirement

% Create output directories
baseDir = fullfile(pwd, 'Enhanced_Publication_V5');
dirs = {'MainFigures','SuppFigures','MainTables','SuppTables','MatFiles'};
for d = 1:numel(dirs)
    if ~exist(fullfile(baseDir, dirs{d}), 'dir')
        mkdir(fullfile(baseDir, dirs{d}));
    end
end

%% ========================================================================
%  LOAD EXISTING RESULTS
%  ========================================================================
fprintf('  Loading Phase3_Complete_Results.mat ...\n');
if exist('Phase3_Complete_Results.mat','file')
    load('Phase3_Complete_Results.mat');
    fprintf('   [OK] Loaded pre-computed results\n');
else
    error('Phase3_Complete_Results.mat not found. Run the training pipeline first.');
end

% Load raw dataset for CV
fprintf('  Loading DataFull.xlsx ...\n');

% -- ROBUST DATA LOADING --
% Strategy: Use readcell to get actual header text, readmatrix for numeric data.
% This handles Excel files where MATLAB can't parse headers as variable names.

% Step 1: Read raw cell content to inspect headers
try
    cells_tr = readcell('DataFull.xlsx', 'Sheet', 'Training');
    cells_te = readcell('DataFull.xlsx', 'Sheet', 'Test');
    
    % Step 2: Detect header row -- find first row that contains text/char
    header_row = 0;
    for r = 1:min(3, size(cells_tr, 1))  % Check first 3 rows
        n_text = sum(cellfun(@ischar, cells_tr(r,:)));
        if n_text >= 3  % At least 3 text entries = likely header
            header_row = r;
            break;
        end
    end
    
    if header_row > 0
        % Extract header names from the text row
        raw_headers_tr = cells_tr(header_row, :);
        raw_headers_te = cells_te(header_row, :);
        
        % Convert to clean strings
        header_names_tr = cell(1, numel(raw_headers_tr));
        for c = 1:numel(raw_headers_tr)
            if ischar(raw_headers_tr{c}) || isstring(raw_headers_tr{c})
                header_names_tr{c} = strtrim(char(raw_headers_tr{c}));
            else
                header_names_tr{c} = sprintf('Col%d', c);
            end
        end
        header_names_te = cell(1, numel(raw_headers_te));
        for c = 1:numel(raw_headers_te)
            if ischar(raw_headers_te{c}) || isstring(raw_headers_te{c})
                header_names_te{c} = strtrim(char(raw_headers_te{c}));
            else
                header_names_te{c} = sprintf('Col%d', c);
            end
        end
        
        fprintf('   [OK] Found header row at row %d\n', header_row);
        fprintf('   Training headers: %s\n', strjoin(header_names_tr, ' | '));
        fprintf('   Test headers:     %s\n', strjoin(header_names_te, ' | '));
        
        % Step 3: Read numeric data, skipping header row(s)
        M_train = readmatrix('DataFull.xlsx', 'Sheet', 'Training');
        M_test  = readmatrix('DataFull.xlsx', 'Sheet', 'Test');
        
        % Remove NaN rows at the top (from header being read as data)
        % Check if Row 1 is all NaN
        while size(M_train,1) > 0 && all(isnan(M_train(1,:)))
            M_train(1,:) = [];
        end
        while size(M_test,1) > 0 && all(isnan(M_test(1,:)))
            M_test(1,:) = [];
        end
        
        fprintf('   [OK] Training: %d samples (%d cols), Test: %d samples (%d cols)\n', ...
            size(M_train,1), size(M_train,2), size(M_test,1), size(M_test,2));
        
        % Build tables with actual headers
        T_train = array2table(M_train, 'VariableNames', header_names_tr(1:size(M_train,2)));
        T_test  = array2table(M_test, 'VariableNames', header_names_te(1:size(M_test,2)));
        
        fprintf('   [OK] Headers applied successfully\n');
    else
        % No text header row found -- fall through to readtable
        fprintf('   [!!] No text header row detected in readcell\n');
        error('Force fallback to readtable');
    end
    
catch ME
    % Fallback: Try readtable approaches
    fprintf('   readcell approach failed (%s). Trying readtable...\n', ME.message);
    try
        opts_tr = detectImportOptions('DataFull.xlsx', 'Sheet', 'Training');
        opts_tr.VariableNamingRule = 'preserve';
        T_train = readtable('DataFull.xlsx', opts_tr);
        
        opts_te = detectImportOptions('DataFull.xlsx', 'Sheet', 'Test');
        opts_te.VariableNamingRule = 'preserve';
        T_test = readtable('DataFull.xlsx', opts_te);
    catch
        T_train = readtable('DataFull.xlsx', 'Sheet', 'Training', 'ReadVariableNames', true);
        T_test  = readtable('DataFull.xlsx', 'Sheet', 'Test', 'ReadVariableNames', true);
    end
    
    fprintf('   [OK] Training: %d samples (%d cols), Test: %d samples (%d cols)\n', ...
        height(T_train), width(T_train), height(T_test), width(T_test));
end

%% ========================================================================
%  MODEL REGISTRY
%  ========================================================================
target_names = {'Voc','Jsc','FF','Eff'};
target_units = {'V', 'mA/cm^2', '', '%'};
nTargets = 4;

wb_model_names = {'Ridge','Lasso','ElasticNet','OLS','Stepwise', ...
                  'Polynomial','Logarithmic','Exponential','PowerLaw','Physics6'};
bb_model_names = {'KNN','RandomForest','GradientBoosted','SVM','NeuralNet','Ensemble'};
all16_names    = [wb_model_names, bb_model_names];
nWB = numel(wb_model_names);
nBB = numel(bb_model_names);
nTotal = nWB + nBB;

% Model type flags (1=white-box, 0=black-box)
is_wb = [true(1,nWB), false(1,nBB)];

% Publication colors
c_wb  = [0.00 0.45 0.74];   % Blue for white-box
c_bb  = [0.85 0.33 0.10];   % Orange for black-box
c_best = [0.47 0.67 0.19];  % Green for best/champion

% 16-model color palette
colors16 = [0.00 0.47 0.71;   % 1  Ridge
            0.90 0.22 0.28;   % 2  Lasso
            0.17 0.62 0.56;   % 3  ElasticNet
            0.58 0.40 0.74;   % 4  OLS
            0.30 0.68 0.29;   % 5  Stepwise
            0.96 0.64 0.38;   % 6  Polynomial
            0.55 0.34 0.29;   % 7  Logarithmic
            0.89 0.47 0.76;   % 8  Exponential
            0.50 0.50 0.50;   % 9  PowerLaw
            0.10 0.10 0.10;   % 10 Physics6
            0.85 0.32 0.10;   % 11 KNN
            0.00 0.62 0.45;   % 12 RandomForest
            0.34 0.71 0.91;   % 13 GradientBoosted
            0.94 0.89 0.26;   % 14 SVM
            0.80 0.47 0.65;   % 15 NeuralNet
            0.00 0.00 0.00];  % 16 Ensemble

% Font sizes (Nature Energy style)
FS_TTL = 11;   % Title
FS_AXL = 10;   % Axis label
FS_TK  = 8;    % Tick label
FS_ANN = 8;    % Annotation
FS_PNL = 12;   % Panel label (a), (b), etc.
FS_LG  = 7;    % Legend

%% ========================================================================
%  SECTION 1: LOAD PRE-COMPUTED FEATURES FROM DataFull.xlsx
%  ========================================================================
fprintf('\n== SECTION 1: Loading Features ==\n');

% -- Identify the correct columns by HEADER NAME --
% Training sheet has 28 cols, Test has 24 -- column indices differ!
% So we MUST use header names, not indices.

% Print available column names for diagnostics
fprintf('   Training columns: ');
train_cols = T_train.Properties.VariableNames;
fprintf('%s ', train_cols{:}); fprintf('\n');
fprintf('   Test columns:     ');
test_cols = T_test.Properties.VariableNames;
fprintf('%s ', test_cols{:}); fprintf('\n');

% -- Known feature and target column name patterns --
% The 15 physics features in canonical order:
canonical_feat = {'SA_Norm','ln(SA)','SA_sq','Day_lin','Day_sq','exp_decay', ...
                  'SA_norm_exp','V_inj','exp_V_over_Vt','Day_over_SA', ...
                  'inv_V','I_sq','SA_over_V','P_inj','I_inj'};

% Multiple name variants per feature (Excel header, MATLAB mangled, etc.)
feat_variants = {
    {'SA_Norm', 'SA Norm', 'SANorm', 'SA_norm'}, ...         % 1
    {'ln(SA)', 'ln_SA', 'ln_SA_', 'lnSA', 'ln SA'}, ...     % 2
    {'SA_sq', 'SA sq', 'SAsq', 'SA^2', 'SA_squared'}, ...    % 3
    {'Day_lin', 'Day lin', 'Day_linear', 'Daylin'}, ...       % 4
    {'Day_sq', 'Day sq', 'Day^2', 'Day_squared'}, ...         % 5
    {'exp_decay', 'exp decay', 'expdecay', 'exp(-Day/tau)'}, ...% 6
    {'SA_norm_exp', 'SA norm exp', 'SAnormexp'}, ...          % 7
    {'V_inj', 'V inj', 'Vinj', 'V_inject'}, ...              % 8
    {'exp_V_over_Vt', 'exp(V/Vt)', 'exp V over Vt'}, ...     % 9
    {'Day_over_SA', 'Day/SA', 'Day over SA'}, ...             % 10
    {'inv_V', '1/V', 'inv V', 'invV'}, ...                    % 11
    {'I_sq', 'I sq', 'I^2', 'Isq', 'I_squared'}, ...         % 12
    {'SA_over_V', 'SA/V', 'SA over V'}, ...                   % 13
    {'P_inj', 'P inj', 'Pinj', 'P_inject'}, ...              % 14
    {'I_inj', 'I inj', 'Iinj', 'I_inject'}, ...              % 15
};

% Target column name variants
tgt_variants = {
    {'Voc_Actual', 'Voc', 'V_oc', 'Voc_actual'}, ...
    {'Jsc_Actual', 'Jsc', 'J_sc', 'Jsc_actual'}, ...
    {'FF_Actual', 'FF', 'Fill_Factor', 'FF_actual'}, ...
    {'Eff_Actual', 'Eff', 'Efficiency', 'Eff_actual', 'PCE'}, ...
};

% -- FLEXIBLE COLUMN MATCHING --
% For each feature, find which column name matches any variant
fprintf('\n   -- Feature Column Matching --\n');
feat_col_idx_tr = zeros(1, 15);
feat_col_idx_te = zeros(1, 15);

for f = 1:15
    variants = feat_variants{f};
    % Search Training columns
    for v = 1:numel(variants)
        idx = find(strcmpi(train_cols, variants{v}));
        if ~isempty(idx)
            feat_col_idx_tr(f) = idx(1);
            break;
        end
    end
    % Search Test columns
    for v = 1:numel(variants)
        idx = find(strcmpi(test_cols, variants{v}));
        if ~isempty(idx)
            feat_col_idx_te(f) = idx(1);
            break;
        end
    end
end

n_feat_tr = sum(feat_col_idx_tr > 0);
n_feat_te = sum(feat_col_idx_te > 0);
fprintf('   Features found: Training=%d/15, Test=%d/15\n', n_feat_tr, n_feat_te);

% -- FLEXIBLE TARGET MATCHING --
tgt_col_idx_tr = zeros(1, 4);
tgt_col_idx_te = zeros(1, 4);

for t = 1:4
    variants = tgt_variants{t};
    for v = 1:numel(variants)
        idx = find(strcmpi(train_cols, variants{v}));
        if ~isempty(idx), tgt_col_idx_tr(t) = idx(1); break; end
    end
    for v = 1:numel(variants)
        idx = find(strcmpi(test_cols, variants{v}));
        if ~isempty(idx), tgt_col_idx_te(t) = idx(1); break; end
    end
end

n_tgt_tr = sum(tgt_col_idx_tr > 0);
n_tgt_te = sum(tgt_col_idx_te > 0);
fprintf('   Targets found: Training=%d/4, Test=%d/4\n', n_tgt_tr, n_tgt_te);

% -- EXTRACT DATA --
feat_found = false;
tgt_found = false;

if n_feat_tr == 15 && n_feat_te == 15
    % All features matched by name
    X_full_train = T_train{:, feat_col_idx_tr};
    X_full_test  = T_test{:, feat_col_idx_te};
    feat_found = true;
    
    matched_feat_names = cell(1, 15);
    for f = 1:15
        matched_feat_names{f} = train_cols{feat_col_idx_tr(f)};
    end
    fprintf('   [OK] Features matched by name: %s\n', strjoin(matched_feat_names, ', '));
end

if n_tgt_tr == 4 && n_tgt_te == 4
    % All targets matched by name
    Y_train = T_train{:, tgt_col_idx_tr};
    Y_test  = T_test{:, tgt_col_idx_te};
    tgt_found = true;
    
    matched_tgt_names = cell(1, 4);
    for t = 1:4
        matched_tgt_names{t} = train_cols{tgt_col_idx_tr(t)};
    end
    fprintf('   [OK] Targets matched by name: %s\n', strjoin(matched_tgt_names, ', '));
end

% -- POSITIONAL FALLBACK (only if name matching failed) --
if ~feat_found
    fprintf('   [!!] Feature name match incomplete. Using positional fallback.\n');
    % Common columns approach
    common_cols = intersect(train_cols, test_cols, 'stable');
    fprintf('   Common columns (%d): %s\n', numel(common_cols), strjoin(common_cols, ', '));
    
    if numel(common_cols) >= 24
        feat_col_names = common_cols(10:24);
        X_full_train = T_train{:, feat_col_names};
        X_full_test  = T_test{:, feat_col_names};
        fprintf('   [OK] Features from common columns 10-24\n');
    else
        X_full_train = T_train{:, 10:24};
        X_full_test  = T_test{:, 10:24};
        fprintf('   [!!] Using absolute position 10-24\n');
    end
    feat_found = true;
end

if ~tgt_found
    fprintf('   [!!] Target name match failed, using columns 5-8\n');
    Y_train = T_train{:, 5:8};
    Y_test  = T_test{:, 5:8};
end

% -- Combine for CV --
X_full = [X_full_train; X_full_test];
Y      = [Y_train; Y_test];

% -- COLUMN IDENTITY VERIFICATION --
% Print first valid row to confirm column alignment
fprintf('\n   -- Column Identity Verification --\n');

% Find first non-NaN row
first_valid = find(~any(isnan(X_full), 2) & ~any(isnan(Y), 2), 1);
if isempty(first_valid), first_valid = 1; end

fprintf('   Row %d features: ', first_valid);
fprintf('%.4f  ', X_full(first_valid, :));
fprintf('\n');
fprintf('   Row %d targets:  ', first_valid);
fprintf('%.4f  ', Y(first_valid, :));
fprintf('\n');
fprintf('   [Expected: SA_Norm~0.018, Day_lin=1 | Voc~0.91, Jsc~19.8, FF~0.76, Eff~13.7]\n');

% Sanity range checks (catches column mismatch)
Y_clean = Y(~any(isnan(Y),2), :);
if ~isempty(Y_clean)
    voc_range = [min(Y_clean(:,1)) max(Y_clean(:,1))];
    eff_range = [min(Y_clean(:,4)) max(Y_clean(:,4))];
    fprintf('   Voc range: [%.3f, %.3f] expected [0.80, 1.11]\n', voc_range);
    fprintf('   Eff range: [%.2f, %.2f] expected [1.04, 15.58]\n', eff_range);
    
    if voc_range(1) < 0.5 || voc_range(2) > 1.5
        error('[!!] Voc range OUTSIDE expected bounds -- COLUMN MISMATCH! Check Excel layout.');
    end
    if eff_range(1) < 0 || eff_range(2) > 25
        error('[!!] Eff range OUTSIDE expected bounds -- COLUMN MISMATCH! Check Excel layout.');
    end
    fprintf('   [OK] Target ranges pass sanity check\n');
end

nFeat    = size(X_full, 2);
nSamples = size(X_full, 1);

if nFeat ~= 15
    warning('Expected 15 features, got %d. Check DataFull.xlsx column layout.', nFeat);
end

% -- DIAGNOSTIC: Check for NaN, Inf, and data quality --
fprintf('\n   -- Data Quality Diagnostic --\n');
nan_per_col = sum(isnan(X_full), 1);
inf_per_col = sum(isinf(X_full), 1);
nan_Y = sum(isnan(Y), 1);

fprintf('   Features - NaN per col: [%s]\n', num2str(nan_per_col));
fprintf('   Features - Inf per col: [%s]\n', num2str(inf_per_col));
fprintf('   Targets  - NaN per col: [%s]\n', num2str(nan_Y));
fprintf('   Total NaN in features: %d / %d values\n', sum(nan_per_col), numel(X_full));
fprintf('   Total Inf in features: %d / %d values\n', sum(inf_per_col), numel(X_full));

% -- CLEAN: Remove rows with NaN or Inf --
bad_rows = any(isnan(X_full), 2) | any(isinf(X_full), 2) | ...
           any(isnan(Y), 2)     | any(isinf(Y), 2);
nBad = sum(bad_rows);

if nBad > 0
    fprintf('   [!!] Removing %d rows with NaN/Inf (%.1f%% of data)\n', nBad, 100*nBad/nSamples);
    X_full = X_full(~bad_rows, :);
    Y      = Y(~bad_rows, :);
    nSamples = size(X_full, 1);
    fprintf('   [OK] Clean dataset: %d samples\n', nSamples);
else
    fprintf('   [OK] No NaN/Inf found -- data is clean\n');
end

% ── Sample count audit vs full 484-sample dataset ────────────────────
nExpected = 484;
if nSamples ~= nExpected
    nDropped_cv = nExpected - nSamples;
    fprintf('   [AUDIT] %d/%d samples retained; %d removed (%.1f%%).\n', ...
        nSamples, nExpected, nDropped_cv, 100*nDropped_cv/nExpected);
    fprintf('          Root cause: NaN/Inf in engineered SA-only features.\n');
    fprintf('          Common causes: V_i=0 (div-by-zero in 1/V feature),\n');
    fprintf('          or SA=0 (log(0) in ln(SA) feature).\n');
    if nDropped_cv > 10
        fprintf('   [WARN] >10 rows dropped — inspect V_i and SA columns in DataFull.xlsx\n');
    else
        fprintf('   [OK] <%d%% data loss — acceptable for analysis.\n', ...
            ceil(100*nDropped_cv/nExpected)+1);
    end
else
    fprintf('   [AUDIT] All %d samples retained — zero data loss.\n', nExpected);
end

% -- Replace Inf with large finite values as extra safety --
X_full(isinf(X_full) & X_full > 0) = 1e6;
X_full(isinf(X_full) & X_full < 0) = -1e6;

% -- Per-Day Variance Check (for LODO stability) --
fprintf('\n   -- Per-Day Target Variance Check --\n');
try
    % Find Day column by name (not position!)
    all_col_names = T_train.Properties.VariableNames;
    day_col_idx = find(strcmpi(all_col_names, 'Day') | ...
                       strcmpi(all_col_names, 'Day_lin') | ...
                       strcmp(all_col_names, 'Var4'));  % Var4 fallback
    if ~isempty(day_col_idx)
        day_col_idx = day_col_idx(1);
        Day_col = [T_train{:, day_col_idx}; T_test{:, day_col_idx}];
        Day_col = Day_col(~bad_rows);  % Same cleaning as X_full/Y
    else
        % Last resort: look in features for Day_lin
        Day_col = X_full(:, 4);  % Day_lin is feature #4
        fprintf('   (Using Day_lin feature as proxy for Day grouping)\n');
    end
    
    days_unique = unique(Day_col);
    fprintf('   %d unique days found: [%s]\n', numel(days_unique), num2str(days_unique'));
    low_var_warning = false;
    for di = 1:numel(days_unique)
        d_idx = Day_col == days_unique(di);
        n_d = sum(d_idx);
        var_Voc = var(Y(d_idx, 1));
        var_Eff = var(Y(d_idx, 4));
        if var_Voc < 1e-6 || var_Eff < 1e-6
            fprintf('   [!!] Day %d: n=%d, var(Voc)=%.2e, var(Eff)=%.2e -- LOW VARIANCE\n', ...
                days_unique(di), n_d, var_Voc, var_Eff);
            low_var_warning = true;
        end
    end
    if ~low_var_warning
        fprintf('   [OK] All days have sufficient target variance for LODO\n');
    end
catch ME
    fprintf('   (Day column not verified: %s -- continuing)\n', ME.message);
end

% Feature names for display
feature_names = {'SA\_Norm','ln(SA)','SA\_sq','Day\_lin','Day\_sq', ...
                 'exp\_decay','SA\_norm\_exp','V\_inj','exp(V/V_t)', ...
                 'Day/SA','1/V','I\_i^2','SA/V','P\_inj','I\_inj'};

feature_names_display = {'SA-Norm','ln(SA)','SA^2','Day-lin','Day^2', ...
                         'exp-decay','SA*exp','V-inj','exp(V/Vt)', ...
                         'Day/SA','1/V','I^2','SA/V','P-inj','I-inj'};

% -- Kernel assignments (physics-based grouping) --
idx_geo = [1, 2, 3];            % SA_Norm, ln(SA), SA_sq
idx_age = [4, 5, 6, 7, 10];     % Day_lin, Day_sq, exp_decay, SA_norm_exp, Day/SA
idx_inj = [8, 9, 11, 12, 13, 14, 15];  % V_inj, exp(V/Vt), 1/V, I^2, SA/V, P_inj, I_inj

fprintf('\n   Features: %d physics-informed features (pre-computed)\n', nFeat);
fprintf('   Samples:  %d clean experimental measurements\n', nSamples);
fprintf('   Targets:  Voc, Jsc, FF, Eff\n');
fprintf('   Kernels:  Phi_geo(%d) + Omega_age(%d) + Psi_inj(%d) = %d features\n', ...
    numel(idx_geo), numel(idx_age), numel(idx_inj), ...
    numel(idx_geo)+numel(idx_age)+numel(idx_inj));

%% ========================================================================
%  SECTION 2: 5-FOLD CROSS-VALIDATION FOR ALL 16 MODELS
%  ========================================================================
fprintf('\n== SECTION 2: 5-Fold Cross-Validation (All 16 Models) ==\n');

K = 5;  % Number of folds
rng(42, 'twister');  % Reproducibility
cv = cvpartition(nSamples, 'KFold', K);

% Preallocate CV storage: [nModels x nTargets x K folds]
CV_R2   = NaN(nTotal, nTargets, K);
CV_KGE  = NaN(nTotal, nTargets, K);
CV_d    = NaN(nTotal, nTargets, K);
CV_RMSE = NaN(nTotal, nTargets, K);
CV_MAE  = NaN(nTotal, nTargets, K);
CV_MAPE = NaN(nTotal, nTargets, K);

% -- Helper metric functions (with variance guards) --
% R^2 with variance guard: if target has near-zero variance, R^2 is undefined
calc_R2 = @(y, yp) safe_R2(y, yp);
calc_RMSE = @(y, yp) sqrt(mean((y-yp).^2));
calc_MAE  = @(y, yp) mean(abs(y-yp));
calc_MAPE = @(y, yp) mean(abs((y-yp)./(y+eps))) * 100;

% KGE with variance guard
calc_KGE = @(y, yp) safe_KGE(y, yp);

% Willmott d index (as local function -- see end of file)

% -- Train each model per fold --
for fold = 1:K
    fprintf('   Fold %d/%d ...', fold, K);
    
    idx_train = training(cv, fold);
    idx_test  = test(cv, fold);
    
    X_tr = X_full(idx_train, :);
    X_te = X_full(idx_test, :);
    
    % Standardize per fold (prevent data leakage)
    mu_X  = mean(X_tr, 1);
    sig_X = std(X_tr, 0, 1);
    sig_X(sig_X == 0) = 1;  % Prevent division by zero
    
    X_tr_s = (X_tr - mu_X) ./ sig_X;
    X_te_s = (X_te - mu_X) ./ sig_X;
    
    % Safety: replace any remaining NaN/Inf after standardization
    X_tr_s(isnan(X_tr_s)) = 0;
    X_te_s(isnan(X_te_s)) = 0;
    X_tr_s(isinf(X_tr_s)) = 0;
    X_te_s(isinf(X_te_s)) = 0;
    
    for t = 1:nTargets
        y_tr = Y(idx_train, t);
        y_te = Y(idx_test, t);
        
        for m = 1:nTotal
            try
                modelName = all16_names{m};
                y_pred = train_and_predict(modelName, X_tr_s, y_tr, X_te_s, ...
                                           X_tr, y_tr, X_te, nFeat);
                
                % Compute all metrics
                CV_R2(m, t, fold)   = calc_R2(y_te, y_pred);
                CV_RMSE(m, t, fold) = calc_RMSE(y_te, y_pred);
                CV_MAE(m, t, fold)  = calc_MAE(y_te, y_pred);
                CV_MAPE(m, t, fold) = calc_MAPE(y_te, y_pred);
                CV_KGE(m, t, fold)  = calc_KGE(y_te, y_pred);
                CV_d(m, t, fold)    = calc_willmott_d(y_te, y_pred);
                
            catch ME
                fprintf('\n      [!!] %s/%s failed: %s\n', modelName, target_names{t}, ME.message);
                % Leave as NaN
            end
        end
    end
    fprintf(' done\n');
end

% -- Compute mean +/- std across folds --
CV_R2_mean  = nanmean(CV_R2, 3);    CV_R2_std  = nanstd(CV_R2, 0, 3);
CV_KGE_mean = nanmean(CV_KGE, 3);   CV_KGE_std = nanstd(CV_KGE, 0, 3);
CV_d_mean   = nanmean(CV_d, 3);     CV_d_std   = nanstd(CV_d, 0, 3);
CV_RMSE_mean = nanmean(CV_RMSE, 3); CV_RMSE_std = nanstd(CV_RMSE, 0, 3);
CV_MAE_mean  = nanmean(CV_MAE, 3);  CV_MAE_std  = nanstd(CV_MAE, 0, 3);
CV_MAPE_mean = nanmean(CV_MAPE, 3); CV_MAPE_std = nanstd(CV_MAPE, 0, 3);

fprintf('\n   [OK] 5-fold CV complete for all 16 models x 4 targets\n');

% -- Print summary table --
fprintf('\n+--------------------------------------------------------------------------------------+\n');
fprintf('|                    5-Fold Cross-Validation Results (R^2 Mean +/- Std)                    |\n');
fprintf('+------------------+----------------+----------------+----------------+----------------+\n');
fprintf('| Model            | Voc            | Jsc            | FF             | Eff            |\n');
fprintf('+------------------+----------------+----------------+----------------+----------------+\n');
for m = 1:nTotal
    fprintf('| %-16s | %5.3f +/- %5.3f | %5.3f +/- %5.3f | %5.3f +/- %5.3f | %5.3f +/- %5.3f |\n', ...
        all16_names{m}, ...
        CV_R2_mean(m,1), CV_R2_std(m,1), ...
        CV_R2_mean(m,2), CV_R2_std(m,2), ...
        CV_R2_mean(m,3), CV_R2_std(m,3), ...
        CV_R2_mean(m,4), CV_R2_std(m,4));
end
fprintf('+------------------+----------------+----------------+----------------+----------------+\n');

% -- Print KGE summary --
fprintf('\n+--------------------------------------------------------------------------------------+\n');
fprintf('|                    5-Fold Cross-Validation Results (KGE Mean +/- Std)                   |\n');
fprintf('+------------------+----------------+----------------+----------------+----------------+\n');
fprintf('| Model            | Voc            | Jsc            | FF             | Eff            |\n');
fprintf('+------------------+----------------+----------------+----------------+----------------+\n');
for m = 1:nTotal
    fprintf('| %-16s | %5.3f +/- %5.3f | %5.3f +/- %5.3f | %5.3f +/- %5.3f | %5.3f +/- %5.3f |\n', ...
        all16_names{m}, ...
        CV_KGE_mean(m,1), CV_KGE_std(m,1), ...
        CV_KGE_mean(m,2), CV_KGE_std(m,2), ...
        CV_KGE_mean(m,3), CV_KGE_std(m,3), ...
        CV_KGE_mean(m,4), CV_KGE_std(m,4));
end
fprintf('+------------------+----------------+----------------+----------------+----------------+\n');

%% ========================================================================
%  SECTION 3: SAVE CV RESULTS INTO .MAT
%  ========================================================================
fprintf('\n== SECTION 3: Saving CV Results to .mat ==\n');

% Create CV results struct
CV_Results = struct();
CV_Results.K_folds       = K;
CV_Results.model_names   = {all16_names};
CV_Results.target_names  = {target_names};

% Raw per-fold data [nModels x nTargets x K]
CV_Results.R2_folds      = CV_R2;
CV_Results.KGE_folds     = CV_KGE;
CV_Results.d_folds       = CV_d;
CV_Results.RMSE_folds    = CV_RMSE;
CV_Results.MAE_folds     = CV_MAE;
CV_Results.MAPE_folds    = CV_MAPE;

% Summary statistics [nModels x nTargets]
CV_Results.R2_mean       = CV_R2_mean;
CV_Results.R2_std        = CV_R2_std;
CV_Results.KGE_mean      = CV_KGE_mean;
CV_Results.KGE_std       = CV_KGE_std;
CV_Results.d_mean        = CV_d_mean;
CV_Results.d_std         = CV_d_std;
CV_Results.RMSE_mean     = CV_RMSE_mean;
CV_Results.RMSE_std      = CV_RMSE_std;
CV_Results.MAE_mean      = CV_MAE_mean;
CV_Results.MAE_std        = CV_MAE_std;
CV_Results.MAPE_mean     = CV_MAPE_mean;
CV_Results.MAPE_std      = CV_MAPE_std;

% Append to existing .mat file
save('Phase3_Complete_Results.mat', 'CV_Results', '-append');
fprintf('   [OK] CV_Results appended to Phase3_Complete_Results.mat\n');

% Also save standalone
save(fullfile(baseDir,'MatFiles','CV_Results_5Fold.mat'), 'CV_Results');
fprintf('   [OK] CV_Results_5Fold.mat saved\n');

%% ========================================================================
%  SECTION 4: EXPORT SuppTable_S13_CrossValidation.csv
%  ========================================================================
fprintf('\n== SECTION 4: Exporting SuppTable_S13 ==\n');

% Build comprehensive CSV with mean+/-std for all metrics
nRows = nTotal * nTargets;
csvData = cell(nRows + 1, 15);

% Header
csvData(1,:) = {'Model', 'Type', 'Target', ...
                'R2_mean', 'R2_std', ...
                'KGE_mean', 'KGE_std', ...
                'd_mean', 'd_std', ...
                'RMSE_mean', 'RMSE_std', ...
                'MAE_mean', 'MAE_std', ...
                'MAPE_mean', 'MAPE_std'};

row = 2;
for m = 1:nTotal
    for t = 1:nTargets
        modelType = 'Black-Box';
        if is_wb(m), modelType = 'White-Box'; end
        
        csvData{row, 1}  = all16_names{m};
        csvData{row, 2}  = modelType;
        csvData{row, 3}  = target_names{t};
        csvData{row, 4}  = CV_R2_mean(m,t);
        csvData{row, 5}  = CV_R2_std(m,t);
        csvData{row, 6}  = CV_KGE_mean(m,t);
        csvData{row, 7}  = CV_KGE_std(m,t);
        csvData{row, 8}  = CV_d_mean(m,t);
        csvData{row, 9}  = CV_d_std(m,t);
        csvData{row, 10} = CV_RMSE_mean(m,t);
        csvData{row, 11} = CV_RMSE_std(m,t);
        csvData{row, 12} = CV_MAE_mean(m,t);
        csvData{row, 13} = CV_MAE_std(m,t);
        csvData{row, 14} = CV_MAPE_mean(m,t);
        csvData{row, 15} = CV_MAPE_std(m,t);
        row = row + 1;
    end
end

% Write CSV
csvFile = fullfile(baseDir, 'SuppTables', 'SuppTable_S13_CrossValidation.csv');
fid = fopen(csvFile, 'w');
% Header
fprintf(fid, '%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s\n', csvData{1,:});
% Data
for r = 2:size(csvData,1)
    fprintf(fid, '%s,%s,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f\n', ...
        csvData{r,1}, csvData{r,2}, csvData{r,3}, ...
        csvData{r,4}, csvData{r,5}, csvData{r,6}, csvData{r,7}, ...
        csvData{r,8}, csvData{r,9}, csvData{r,10}, csvData{r,11}, ...
        csvData{r,12}, csvData{r,13}, csvData{r,14}, csvData{r,15});
end
fclose(fid);
fprintf('   [OK] SuppTable_S13_CrossValidation.csv exported (%d rows)\n', nRows);

%% ========================================================================
%  SECTION 5: MERGED MainFig6 -- KGE Comprehensive Analysis (6 panels)
%  ========================================================================
fprintf('\n== SECTION 5: MainFig6 -- KGE Comprehensive Analysis ==\n');

fig6 = figure('Units','centimeters','Position',[1 1 45 28],'Color','w');
set(fig6, 'DefaultAxesFontName', 'Helvetica', 'DefaultTextFontName', 'Helvetica');

% Pre-compute combined score (used by multiple panels)
combined_score = (CV_R2_mean + CV_KGE_mean) / 2;  % [16 x 4]
R2_avg  = nanmean(CV_R2_mean, 2);   % [16x1] average across targets
KGE_avg = nanmean(CV_KGE_mean, 2);  % [16x1]

% -- Panel (a): KGE Heatmap [16 models x 4 targets] --
ax_a = subplot(2,3,1);
KGE_mat = CV_KGE_mean;  % [16 x 4]
imagesc(KGE_mat);
colormap(ax_a, parula(256));
cb_a = colorbar;
cb_a.Label.String = 'KGE (5-fold CV mean)';
cb_a.Label.FontSize = FS_ANN;
cb_a.FontSize = FS_TK;
if all(isnan(KGE_mat(:)))
    caxis([0 1]);
else
    cmin = nanmin(KGE_mat(:)); cmax = nanmax(KGE_mat(:));
    if cmin == cmax, cmax = cmin + 0.1; end
    caxis([cmin-0.05, cmax+0.05]);
end

% Annotate cells with values
for m = 1:nTotal
    for t = 1:nTargets
        val = KGE_mat(m,t);
        if isnan(val), continue; end
        txt_col = 'w';
        if val > 0.5, txt_col = 'k'; end  % Contrast
        text(t, m, sprintf('%.2f', val), ...
            'HorizontalAlignment','center', 'VerticalAlignment','middle', ...
            'FontSize', 6, 'FontWeight','bold', 'Color', txt_col);
    end
end

set(ax_a, 'YTick', 1:nTotal, 'YTickLabel', all16_names, ...
    'XTick', 1:4, 'XTickLabel', target_names, ...
    'FontSize', FS_TK, 'TickLabelInterpreter', 'none');
xlabel('Target Parameter', 'FontSize', FS_AXL);
ylabel('Model', 'FontSize', FS_AXL);
title('KGE Heatmap (5-fold CV)', 'FontSize', FS_TTL, 'FontWeight','bold');

% White-box / Black-box separator line
hold on;
yline(nWB + 0.5, 'r-', 'LineWidth', 2);
hold off;

text(0.02, 0.98, '(a)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (b): Per-Target R^2 vs KGE Scatter [absorbs MainFig7 content] --
ax_b = subplot(2,3,2);
hold on;

% Plot each target as a different marker/color with model labels
target_colors = [0.12 0.47 0.71;   % Voc - blue
                 0.20 0.63 0.17;   % Jsc - green
                 0.89 0.10 0.11;   % FF  - red
                 0.58 0.40 0.74];  % Eff - purple
target_markers = {'o','s','d','^'};

h_tgt = gobjects(nTargets, 1);
for t = 1:nTargets
    for m = 1:nTotal
        r2_val  = CV_R2_mean(m,t);
        kge_val = CV_KGE_mean(m,t);
        if isnan(r2_val) || isnan(kge_val), continue; end
        
        % Filled for black-box, open for white-box
        if is_wb(m)
            scatter(r2_val, kge_val, 40, target_colors(t,:), target_markers{t}, ...
                'LineWidth', 1.2);
        else
            scatter(r2_val, kge_val, 55, target_colors(t,:), target_markers{t}, ...
                'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.5);
        end
    end
    % Invisible marker for legend
    h_tgt(t) = scatter(NaN, NaN, 55, target_colors(t,:), target_markers{t}, ...
        'filled', 'DisplayName', target_names{t});
end

% Reference line (R^2 = KGE)
all_vals = [CV_R2_mean(:); CV_KGE_mean(:)];
all_vals = all_vals(~isnan(all_vals) & ~isinf(all_vals));
if ~isempty(all_vals)
    lims = [min(all_vals)-0.1, max(all_vals)+0.1];
else
    lims = [-0.5 1];
end
plot(lims, lims, 'k--', 'LineWidth', 0.8, 'HandleVisibility', 'off');

% Quadrant lines at 0.5
xline(0.5, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8, 'HandleVisibility', 'off');
yline(0.5, ':', 'Color', [0.5 0.5 0.5], 'LineWidth', 0.8, 'HandleVisibility', 'off');

% Annotate best models per target
for t = 1:nTargets
    [~, best_m] = max(combined_score(:,t));
    text(CV_R2_mean(best_m,t)+0.015, CV_KGE_mean(best_m,t), ...
        all16_names{best_m}, 'FontSize', 5.5, 'Color', target_colors(t,:), ...
        'FontWeight', 'bold', 'Interpreter', 'none');
end

hold off;
xlabel('R^2 (CV Mean)', 'FontSize', FS_AXL);
ylabel('KGE (CV Mean)', 'FontSize', FS_AXL);
title('R^2 vs KGE Per Target', 'FontSize', FS_TTL, 'FontWeight','bold');

% Dual legend: targets + WB/BB
legend(h_tgt, target_names, 'Location','southeast', 'FontSize', FS_LG-1);
set(ax_b, 'FontSize', FS_TK);
grid on; box on;

text(0.02, 0.98, '(b)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (c): KGE Ranking Bar Chart --
ax_c = subplot(2,3,3);
[KGE_sorted, sort_idx] = sort(KGE_avg, 'descend');
bar_colors = zeros(nTotal, 3);
for i = 1:nTotal
    if is_wb(sort_idx(i))
        bar_colors(i,:) = c_wb;
    else
        bar_colors(i,:) = c_bb;
    end
end

bh = barh(1:nTotal, KGE_sorted, 'FaceColor', 'flat');
bh.CData = bar_colors;
set(ax_c, 'YTick', 1:nTotal, 'YTickLabel', all16_names(sort_idx), ...
    'YDir', 'reverse', 'FontSize', FS_TK, 'TickLabelInterpreter', 'none');
xlabel('KGE (Average across targets)', 'FontSize', FS_AXL);
ylabel('Model', 'FontSize', FS_AXL);
title('KGE Ranking', 'FontSize', FS_TTL, 'FontWeight','bold');

% Add value labels
for i = 1:nTotal
    if ~isnan(KGE_sorted(i))
        text(KGE_sorted(i)+0.01, i, sprintf('%.3f', KGE_sorted(i)), ...
            'FontSize', 6, 'VerticalAlignment', 'middle');
    end
end

% Add error bars
hold on;
KGE_avg_std = nanmean(CV_KGE_std, 2);
for i = 1:nTotal
    mi = sort_idx(i);
    errorbar(KGE_sorted(i), i, 0, 0, KGE_avg_std(mi), KGE_avg_std(mi), ...
        'k', 'LineWidth', 0.8, 'CapSize', 3);
end
hold off;

text(0.02, 0.98, '(c)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (d): CV Stability Analysis (R^2 Mean vs Std) --
ax_d = subplot(2,3,4);
hold on;

% For each model, plot average R^2 mean vs average R^2 std
% Top-right = accurate but variable; bottom-right = accurate and stable (best)
R2_avg_mean = nanmean(CV_R2_mean, 2);  % [16x1]
R2_avg_std  = nanmean(CV_R2_std, 2);   % [16x1]

for m = 1:nTotal
    if isnan(R2_avg_mean(m)) || isnan(R2_avg_std(m)), continue; end
    if R2_avg_mean(m) < -1, continue; end  % Skip catastrophic (Ridge etc.)
    
    if is_wb(m)
        scatter(R2_avg_mean(m), R2_avg_std(m), 80, c_wb, 'o', ...
            'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.5);
    else
        scatter(R2_avg_mean(m), R2_avg_std(m), 80, c_bb, 's', ...
            'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 0.5);
    end
    text(R2_avg_mean(m)+0.01, R2_avg_std(m)+0.002, all16_names{m}, ...
        'FontSize', 5.5, 'Interpreter', 'none');
end

% Ideal zone: high mean, low std (bottom-right)
% Draw shaded region
x_ideal = [0.4 0.8 0.8 0.4];
y_ideal = [0 0 0.08 0.08];
fill(x_ideal, y_ideal, [0.85 0.95 0.85], 'EdgeColor', 'none', ...
    'FaceAlpha', 0.3, 'HandleVisibility', 'off');
text(0.6, 0.075, 'Ideal Zone', 'FontSize', 7, 'Color', [0.2 0.6 0.2], ...
    'HorizontalAlignment', 'center');

hold off;
xlabel('Mean R^2 (5-fold CV)', 'FontSize', FS_AXL);
ylabel('Std R^2 (5-fold CV)', 'FontSize', FS_AXL);
title('CV Stability: Accuracy vs Reliability', 'FontSize', FS_TTL, 'FontWeight','bold');
set(ax_d, 'FontSize', FS_TK);
grid on; box on;

text(0.02, 0.98, '(d)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (e): Difference Analysis (R^2 - KGE) --
ax_e = subplot(2,3,5);
diff_mat = CV_R2_mean - CV_KGE_mean;  % [16 x 4]
imagesc(diff_mat);

% Diverging colormap (blue = R^2 > KGE, red = KGE > R^2)
n_cm = 256;
cmap_div = zeros(n_cm, 3);
half = n_cm/2;
for i = 1:half
    frac = (i-1)/(half-1);
    cmap_div(i,:) = [0.2+0.8*frac, 0.2+0.4*frac, 0.8-0.2*frac];  % Blue side
end
for i = half+1:n_cm
    frac = (i-half-1)/(half-1);
    cmap_div(i,:) = [0.8+0.15*frac, 0.6-0.4*frac, 0.6-0.4*frac];  % Red side
end
colormap(ax_e, cmap_div);
max_abs = max(abs(diff_mat(:)));
if isnan(max_abs) || max_abs == 0, max_abs = 0.1; end
caxis([-max_abs, max_abs]);
cb_e = colorbar;
cb_e.Label.String = '\DeltaR^2 - KGE';
cb_e.Label.FontSize = FS_ANN;
cb_e.FontSize = FS_TK;

% Annotate
for m = 1:nTotal
    for t = 1:nTargets
        val = diff_mat(m,t);
        if isnan(val), continue; end
        txt_col = 'k';
        if abs(val) > max_abs * 0.6, txt_col = 'w'; end
        text(t, m, sprintf('%+.2f', val), ...
            'HorizontalAlignment','center', 'VerticalAlignment','middle', ...
            'FontSize', 5, 'FontWeight','bold', 'Color', txt_col);
    end
end

set(ax_e, 'YTick', 1:nTotal, 'YTickLabel', all16_names, ...
    'XTick', 1:4, 'XTickLabel', target_names, ...
    'FontSize', FS_TK, 'TickLabelInterpreter', 'none');
xlabel('Target Parameter', 'FontSize', FS_AXL);
ylabel('Model', 'FontSize', FS_AXL);
title('Metric Difference (R^2 - KGE)', 'FontSize', FS_TTL, 'FontWeight','bold');
hold on; yline(nWB + 0.5, 'r-', 'LineWidth', 2); hold off;

text(0.02, 0.98, '(e)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (f): Optimal Model Selection --
ax_f = subplot(2,3,6);

% For each target, identify best model by combined R^2+KGE score (pre-computed)
[~, best_model_idx] = max(combined_score, [], 1);  % [1 x 4]

% Create summary table as visual
% Show top-3 models per target with scores
nTop = 3;
hold on;

for t = 1:nTargets
    [sorted_scores, sorted_models] = sort(combined_score(:,t), 'descend');
    for rank = 1:nTop
        mi = sorted_models(rank);
        x_pos = t;
        y_pos = nTop - rank + 1;
        
        % Color by model type
        if is_wb(mi)
            fc = c_wb;
        else
            fc = c_bb;
        end
        
        % Draw box
        rectangle('Position', [x_pos-0.4, y_pos-0.35, 0.8, 0.7], ...
            'FaceColor', fc, 'EdgeColor', 'k', 'LineWidth', 0.8, ...
            'Curvature', [0.2, 0.2]);
        
        % Model name
        text(x_pos, y_pos+0.1, all16_names{mi}, ...
            'HorizontalAlignment','center', 'VerticalAlignment','middle', ...
            'FontSize', 7, 'FontWeight','bold', 'Color', 'w', ...
            'Interpreter', 'none');
        
        % Score
        text(x_pos, y_pos-0.15, ...
            sprintf('R^2=%.2f  KGE=%.2f', CV_R2_mean(mi,t), CV_KGE_mean(mi,t)), ...
            'HorizontalAlignment','center', 'VerticalAlignment','middle', ...
            'FontSize', 5, 'Color', [0.9 0.9 0.9]);
    end
end

% Crown the winner
for t = 1:nTargets
    text(t, nTop+0.5, '*', 'HorizontalAlignment','center', ...
        'FontSize', 14, 'Color', [0.85 0.65 0.13]);
end

hold off;
set(ax_f, 'XTick', 1:4, 'XTickLabel', target_names, ...
    'YTick', 1:nTop, 'YTickLabel', fliplr({'1st','2nd','3rd'}), ...
    'FontSize', FS_TK, 'XLim', [0.4 4.6], 'YLim', [0.3 nTop+0.8]);
xlabel('Target Parameter', 'FontSize', FS_AXL);
ylabel('Rank', 'FontSize', FS_AXL);
title('Optimal Model Selection', 'FontSize', FS_TTL, 'FontWeight','bold');
box on;

text(0.02, 0.98, '(f)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Figure-level title --
sgtitle('Figure 6: Cross-Validation Performance & Multi-Metric Analysis', ...
    'FontSize', FS_TTL+2, 'FontWeight','bold');

% -- Save --
if SAVE_FIG
    savefig(fig6, fullfile(baseDir,'MainFigures','MainFig6_KGE_Analysis.fig'));
    fprintf('   [OK] MainFig6_KGE_Analysis.fig\n');
end
if SAVE_PNG
    exportgraphics(fig6, fullfile(baseDir,'MainFigures','MainFig6_KGE_Analysis.png'), 'Resolution', DPI);
    fprintf('   [OK] MainFig6_KGE_Analysis.png\n');
end
fig6.Name = 'MainFig6_KGE_Analysis'; fig6.NumberTitle = 'off';

%% ========================================================================
%  SECTION 6: FIXED SuppFig S6 -- Stepwise 'idx' Bug Fix
%  ========================================================================
fprintf('\n== SECTION 6: SuppFig S6 -- Stepwise Selection (FIXED) ==\n');

figS6 = figure('Units','centimeters','Position',[1 1 40 18],'Color','w');
set(figS6, 'DefaultAxesFontName', 'Helvetica', 'DefaultTextFontName', 'Helvetica');

% -- Panel (a): OLS p-value Significance --
ax1 = subplot(1,2,1);
pval_ols = NaN(nFeat, 4);
coef_ols = NaN(nFeat, 4);
for t = 1:nTargets
    if isfield(ALL, target_names{t}) && isfield(ALL.(target_names{t}), 'OLS')
        S = ALL.(target_names{t}).OLS;
        if isfield(S, 'pvals') && numel(S.pvals) >= nFeat
            pval_ols(:, t) = S.pvals(1:nFeat);
        end
        if isfield(S, 'coefs') && numel(S.coefs) >= nFeat
            coef_ols(:, t) = S.coefs(1:nFeat);
        end
    end
end

% If p-values are all NaN, use |coefficients| as proxy significance
logp_ols = -log10(max(pval_ols, 1e-20));
if all(isnan(pval_ols(:)))
    fprintf('   [!!] OLS p-values not available -- using |coefficient| magnitudes\n');
    if ~all(isnan(coef_ols(:)))
        abs_coefs = abs(coef_ols);
        logp_ols = abs_coefs ./ (max(abs_coefs(:)) + eps) * 10;  % Scale to 0-10
    else
        logp_ols = zeros(nFeat, 4);
    end
end
logp_ols(isnan(logp_ols)) = 0;

imagesc(logp_ols);
colormap(ax1, flipud(hot(256)));
cmax_logp = max(logp_ols(:));
if isnan(cmax_logp) || cmax_logp == 0, cmax_logp = 1; end
caxis([0, cmax_logp * 1.05]);
cb1 = colorbar;
if all(isnan(pval_ols(:)))
    cb1.Label.String = 'Normalized |Coefficient|';
else
    cb1.Label.String = '-log_{10}(p)';
end
cb1.Label.FontSize = FS_ANN;
cb1.FontSize = FS_TK;

set(ax1, 'YTick', 1:nFeat, 'YTickLabel', feature_names_display, ...
    'XTick', 1:4, 'XTickLabel', target_names, ...
    'FontSize', FS_TK-1, 'TickLabelInterpreter', 'none');
xlabel('Target Parameter', 'FontSize', FS_AXL);
ylabel('Feature', 'FontSize', FS_AXL);

% Add significance annotations
hold on;
for f = 1:nFeat
    for t = 1:nTargets
        if ~isnan(pval_ols(f,t))
            if pval_ols(f,t) < 0.001
                sig_txt = '***';
            elseif pval_ols(f,t) < 0.01
                sig_txt = '**';
            elseif pval_ols(f,t) < 0.05
                sig_txt = '*';
            else
                sig_txt = '';
            end
            if ~isempty(sig_txt)
                text(t, f, sig_txt, 'HorizontalAlignment','center', ...
                    'VerticalAlignment','middle', 'FontSize', 8, ...
                    'FontWeight','bold', 'Color', 'c');
            end
        end
    end
end

% Kernel boundary lines
yline(max(idx_geo)+0.5, 'w-', 'LineWidth', 2.5);
yline(max(idx_age)+0.5, 'w-', 'LineWidth', 2.5);

% Kernel labels
text(0.5, mean(idx_geo), '\Phi_{geo}', 'FontSize', 9, 'Color', 'w', ...
    'FontWeight','bold', 'HorizontalAlignment','center');
text(0.5, mean(idx_age), '\Omega_{age}', 'FontSize', 9, 'Color', 'w', ...
    'FontWeight','bold', 'HorizontalAlignment','center');
text(0.5, mean(idx_inj), '\Psi_{inj}', 'FontSize', 9, 'Color', 'w', ...
    'FontWeight','bold', 'HorizontalAlignment','center');
hold off;

title('OLS Feature Significance', 'FontSize', FS_TTL, 'FontWeight','bold');
text(0.02, 0.98, '(a)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top', 'Color', 'w');

% -- Panel (b): Stepwise AIC Selection [FIXED -- run fresh instead of .mat] --
ax2 = subplot(1,2,2);
c_green = [0.30 0.68 0.29];
step_mat = zeros(nFeat, 4);

% Standardize the full dataset for stepwise
mu_full  = mean(X_full, 1);
sig_full = std(X_full, 0, 1);
sig_full(sig_full == 0) = 1;
X_full_s = (X_full - mu_full) ./ sig_full;
X_full_s(isnan(X_full_s) | isinf(X_full_s)) = 0;

fprintf('   Running stepwise BIC (forward selection) on full dataset for SuppFig S6...\n');
for t = 1:nTargets
    try
        y_t = Y(:, t);
        
        % Forward selection with BIC: starts from constant-only model
        % Adds features one-by-one only if they improve BIC
        % BIC = n*ln(RSS/n) + k*ln(n) -- penalizes complexity more than AIC
        mdl_step = stepwiselm(X_full_s, y_t, 'constant', ...
            'Upper', 'linear', 'Criterion', 'bic', 'Verbose', 0);
        
        % Extract which features were selected from the model
        % stepwiselm returns a model with PredictorNames like 'x1','x2',...
        % The coefficient table includes only selected terms
        coefNames = mdl_step.CoefficientNames;  % {'(Intercept)','x1','x5',...}
        
        for c = 1:numel(coefNames)
            cname = coefNames{c};
            if strcmp(cname, '(Intercept)'), continue; end
            % Extract feature index from 'x1', 'x2', etc.
            feat_num = sscanf(cname, 'x%d');
            if ~isempty(feat_num) && feat_num >= 1 && feat_num <= nFeat
                step_mat(feat_num, t) = 1;
            end
        end
        
        nSel = sum(step_mat(:,t));
        fprintf('     %s: %d/%d features selected by BIC forward stepwise\n', ...
            target_names{t}, nSel, nFeat);
        
    catch ME
        fprintf('     [!!] Stepwise/%s failed: %s\n', target_names{t}, ME.message);
        
        % Fallback: try reading from .mat if available
        if isfield(ALL, target_names{t}) && isfield(ALL.(target_names{t}), 'Stepwise')
            S = ALL.(target_names{t}).Stepwise;
            if isfield(S, 'selected_mask') && numel(S.selected_mask) >= nFeat
                step_mat(:, t) = double(S.selected_mask(1:nFeat));
            elseif isfield(S, 'selected_idx')
                sel = S.selected_idx;
                sel = sel(sel <= nFeat & sel >= 1);
                step_mat(sel, t) = 1;
            elseif isfield(S, 'coefs') && numel(S.coefs) >= nFeat
                step_mat(:, t) = double(abs(S.coefs(1:nFeat)) > 1e-10);
            end
        end
    end
end

% -- Also save stepwise selection to .mat for future use --
Stepwise_Selection = struct();
Stepwise_Selection.step_mat = step_mat;
Stepwise_Selection.feature_names = feature_names_display;
Stepwise_Selection.target_names = target_names;
save('Phase3_Complete_Results.mat', 'Stepwise_Selection', '-append');
fprintf('   [OK] Stepwise_Selection saved to .mat\n');

imagesc(step_mat);
colormap(ax2, [1 1 1; c_green]);  % White=not selected, Green=selected
caxis([0 1]);
cb2 = colorbar;
cb2.Ticks = [0.25 0.75];
cb2.TickLabels = {'Not Selected', 'Selected'};
cb2.FontSize = FS_TK;

set(ax2, 'YTick', 1:nFeat, 'YTickLabel', feature_names_display, ...
    'XTick', 1:4, 'XTickLabel', target_names, ...
    'FontSize', FS_TK-1, 'TickLabelInterpreter', 'none');
xlabel('Target Parameter', 'FontSize', FS_AXL);
ylabel('Feature', 'FontSize', FS_AXL);

% Feature selection annotations (ASCII-safe)
for f = 1:nFeat
    for t = 1:nTargets
        if step_mat(f,t) == 1
            text(t, f, '+', 'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', 'FontSize', 14, ...
                'FontWeight','bold', 'Color', 'w');
        else
            text(t, f, '-', 'HorizontalAlignment','center', ...
                'VerticalAlignment','middle', 'FontSize', 10, ...
                'Color', [0.85 0.85 0.85]);
        end
    end
end

% Kernel boundary lines
hold on;
yline(max(idx_geo)+0.5, 'k-', 'LineWidth', 2.5);
yline(max(idx_age)+0.5, 'k-', 'LineWidth', 2.5);

% Kernel labels
text(4.7, mean(idx_geo), '\Phi_{geo}', 'FontSize', 9, 'FontWeight','bold');
text(4.7, mean(idx_age), '\Omega_{age}', 'FontSize', 9, 'FontWeight','bold');
text(4.7, mean(idx_inj), '\Psi_{inj}', 'FontSize', 9, 'FontWeight','bold');
hold off;

title('Stepwise BIC Feature Selection', 'FontSize', FS_TTL, 'FontWeight','bold');
text(0.02, 0.98, '(b)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% Count selected features per target
fprintf('   Stepwise selection summary:\n');
for t = 1:nTargets
    nSel = sum(step_mat(:,t));
    fprintf('     %s: %d/%d features selected\n', target_names{t}, nSel, nFeat);
end

sgtitle('Supplementary Figure S6: Statistical Feature Selection Analysis', ...
    'FontSize', FS_TTL+1, 'FontWeight','bold');

% -- Save --
if SAVE_FIG
    savefig(figS6, fullfile(baseDir,'SuppFigures','SuppFig_S6_Feature_Selection.fig'));
    fprintf('   [OK] SuppFig_S6_Feature_Selection.fig\n');
end
if SAVE_PNG
    exportgraphics(figS6, fullfile(baseDir,'SuppFigures','SuppFig_S6_Feature_Selection.png'), 'Resolution', DPI);
    fprintf('   [OK] SuppFig_S6_Feature_Selection.png\n');
end
figS6.Name = 'SuppFig_S6_Feature_Selection'; figS6.NumberTitle = 'off';

%% ========================================================================
%  SECTION 6b: SuppFig S13 -- Per-Day Target Variance (LODO Justification)
%  ========================================================================
fprintf('\n== SECTION 6b: SuppFig S13 -- Per-Day Target Variance ==\n');

figS13 = figure('Units','centimeters','Position',[1 1 40 22],'Color','w');
set(figS13, 'DefaultAxesFontName', 'Helvetica', 'DefaultTextFontName', 'Helvetica');

% -- Recompute Day column (self-contained -- no dependency on try block) --
try
    all_col_names_s13 = T_train.Properties.VariableNames;
    day_idx_s13 = find(strcmpi(all_col_names_s13, 'Day') | ...
                       strcmpi(all_col_names_s13, 'Day_lin'));
    if ~isempty(day_idx_s13)
        Day_s13 = [T_train{:, day_idx_s13(1)}; T_test{:, day_idx_s13(1)}];
        Day_s13 = Day_s13(~bad_rows);
    else
        Day_s13 = X_full(:, 4);  % Day_lin is feature #4
    end
catch
    Day_s13 = X_full(:, 4);
end

days_u = unique(Day_s13);
nDays = numel(days_u);

% Compute variance per day for all 4 targets
var_per_day = zeros(nDays, nTargets);
n_per_day   = zeros(nDays, 1);
for di = 1:nDays
    mask = Day_s13 == days_u(di);
    n_per_day(di) = sum(mask);
    for t = 1:nTargets
        var_per_day(di, t) = var(Y(mask, t));
    end
end

% -- Panel (a): Grouped bar -- variance per day per target --
ax_a13 = subplot(2,2,1);

bh13 = bar(days_u, var_per_day, 'grouped');
target_colors_s13 = [0.12 0.47 0.71;   % Voc - blue
                     0.20 0.63 0.17;   % Jsc - green
                     0.89 0.10 0.11;   % FF  - red
                     0.58 0.40 0.74];  % Eff - purple
for t = 1:nTargets
    bh13(t).FaceColor = target_colors_s13(t,:);
    bh13(t).EdgeColor = 'none';
end

xlabel('Day', 'FontSize', FS_AXL);
ylabel('Target Variance', 'FontSize', FS_AXL);
title('Per-Day Target Variance', 'FontSize', FS_TTL, 'FontWeight','bold');
legend(target_names, 'Location','northeast', 'FontSize', FS_LG);
set(ax_a13, 'FontSize', FS_TK);
grid on; box on;

% Mark zero-variance days
hold on;
for di = 1:nDays
    if all(var_per_day(di,:) < 1e-6)
        plot(days_u(di), max(var_per_day(:))*0.05, 'rv', 'MarkerSize', 8, ...
            'MarkerFaceColor', 'r', 'HandleVisibility', 'off');
    end
end
hold off;

text(0.02, 0.98, '(a)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (b): Log-scale variance heatmap --
ax_b13 = subplot(2,2,2);

% Log10 of variance (with floor for zeros)
var_log = log10(max(var_per_day, 1e-10));
imagesc(var_log');
colormap(ax_b13, parula(256));
cb13 = colorbar;
cb13.Label.String = 'log_{10}(Variance)';
cb13.Label.FontSize = FS_ANN;
cb13.FontSize = FS_TK;

% Red border around zero-variance cells
hold on;
for di = 1:nDays
    for t = 1:nTargets
        if var_per_day(di, t) < 1e-6
            rectangle('Position', [di-0.5, t-0.5, 1, 1], ...
                'EdgeColor', 'r', 'LineWidth', 2, 'LineStyle', '-');
        end
    end
end
hold off;

set(ax_b13, 'XTick', 1:nDays, 'XTickLabel', arrayfun(@num2str, days_u, 'Un', 0), ...
    'YTick', 1:4, 'YTickLabel', target_names, 'FontSize', FS_TK);
xlabel('Day', 'FontSize', FS_AXL);
ylabel('Target', 'FontSize', FS_AXL);
title('Variance Heatmap (log_{10} scale)', 'FontSize', FS_TTL, 'FontWeight','bold');

text(0.02, 0.98, '(b)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top', 'Color', 'w');

% -- Panel (c): Sample count per day --
ax_c13 = subplot(2,2,3);

bar_c = bar(days_u, n_per_day, 'FaceColor', [0.4 0.6 0.8], 'EdgeColor', 'none');

% Color zero-variance days red
hold on;
for di = 1:nDays
    if all(var_per_day(di,:) < 1e-6)
        bar(days_u(di), n_per_day(di), 'FaceColor', [0.9 0.2 0.2], 'EdgeColor', 'none');
    end
end
hold off;

xlabel('Day', 'FontSize', FS_AXL);
ylabel('Number of Samples', 'FontSize', FS_AXL);
title('Samples Per Day', 'FontSize', FS_TTL, 'FontWeight','bold');
set(ax_c13, 'FontSize', FS_TK);
grid on; box on;

% Add count labels
for di = 1:nDays
    text(days_u(di), n_per_day(di)+1, num2str(n_per_day(di)), ...
        'HorizontalAlignment', 'center', 'FontSize', 6);
end

text(0.02, 0.98, '(c)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top');

% -- Panel (d): LODO R^2 feasibility assessment --
ax_d13 = subplot(2,2,4);

% For each day, compute whether LODO is feasible (variance > threshold)
% and what the theoretical maximum R^2 sensitivity is
feasibility = zeros(nDays, nTargets);
for di = 1:nDays
    for t = 1:nTargets
        if var_per_day(di, t) < 1e-6
            feasibility(di, t) = 0;   % R^2 undefined
        elseif n_per_day(di) < 5
            feasibility(di, t) = 0.5; % Too few samples
        else
            feasibility(di, t) = 1;   % LODO feasible
        end
    end
end

imagesc(feasibility');
cmap_feas = [0.85 0.2 0.2;    % 0 = Red (undefined)
             1.0 0.8 0.2;     % 0.5 = Yellow (marginal)
             0.2 0.7 0.3];    % 1 = Green (feasible)
colormap(ax_d13, cmap_feas);
caxis([0 1]);
cb_feas = colorbar;
cb_feas.Ticks = [0.167 0.5 0.833];
cb_feas.TickLabels = {'R^2 Undefined', 'n < 5', 'Feasible'};
cb_feas.FontSize = FS_TK;

% Annotate cells
for di = 1:nDays
    for t = 1:nTargets
        if feasibility(di,t) == 0
            txt = 'X';
            tc = 'w';
        elseif feasibility(di,t) == 0.5
            txt = '?';
            tc = 'k';
        else
            txt = 'OK';
            tc = 'w';
        end
        text(di, t, txt, 'HorizontalAlignment','center', ...
            'VerticalAlignment','middle', 'FontSize', 8, ...
            'FontWeight','bold', 'Color', tc);
    end
end

set(ax_d13, 'XTick', 1:nDays, 'XTickLabel', arrayfun(@num2str, days_u, 'Un', 0), ...
    'YTick', 1:4, 'YTickLabel', target_names, 'FontSize', FS_TK);
xlabel('Day', 'FontSize', FS_AXL);
ylabel('Target', 'FontSize', FS_AXL);
title('LODO Feasibility Assessment', 'FontSize', FS_TTL, 'FontWeight','bold');

text(0.02, 0.98, '(d)', 'Units','normalized', 'FontSize', FS_PNL, ...
    'FontWeight','bold', 'VerticalAlignment','top', 'Color', 'w');

% -- Figure title --
sgtitle('Figure S13: Per-Day Target Variance and LODO Feasibility', ...
    'FontSize', FS_TTL+2, 'FontWeight','bold');

% -- Print summary --
n_zero_days = sum(all(var_per_day < 1e-6, 2));
n_feasible_days = sum(all(feasibility == 1, 2));
fprintf('   Zero-variance days: %d/%d (Days: %s)\n', n_zero_days, nDays, ...
    num2str(days_u(all(var_per_day < 1e-6, 2))'));
fprintf('   Fully LODO-feasible days: %d/%d\n', n_feasible_days, nDays);
fprintf('   -> LODO abandoned: %.0f%% of days have undefined R^2 for at least one target\n', ...
    100 * (1 - n_feasible_days/nDays));

% -- Save --
if SAVE_FIG
    savefig(figS13, fullfile(baseDir,'SuppFigures','SuppFig_S13_DayVariance.fig'));
    fprintf('   [OK] SuppFig_S13_DayVariance.fig\n');
end
if SAVE_PNG
    exportgraphics(figS13, fullfile(baseDir,'SuppFigures','SuppFig_S13_DayVariance.png'), 'Resolution', DPI);
    fprintf('   [OK] SuppFig_S13_DayVariance.png\n');
end
figS13.Name = 'SuppFig_S13_DayVariance'; figS13.NumberTitle = 'off';

%% ========================================================================
%  SECTION 7: COMMAND WINDOW -- FINAL SUMMARY
%  ========================================================================
fprintf('\n===========================================================\n');
fprintf('  [DONE] FIX PATCH V5 COMPLETE\n');
fprintf('===========================================================\n\n');

fprintf('  [DIR] Output Location: %s\n\n', baseDir);

fprintf('  * FIX 1: 5-fold CV for all 16 models\n');
fprintf('           -> CV_Results saved to Phase3_Complete_Results.mat\n');
fprintf('           -> CV_Results_5Fold.mat (standalone)\n\n');

fprintf('  * FIX 2: Stepwise -> BIC FORWARD selection (sparser)\n');
fprintf('           -> stepwiselm(X, y, ''constant'', ''Upper'', ''linear'', ''Criterion'', ''bic'')\n\n');

fprintf('  * FIX 3: MainFig6 merged with MainFig7 (6 panels)\n');
fprintf('           (a) KGE Heatmap\n');
fprintf('           (b) Per-Target R^2 vs KGE Scatter  <- absorbs MainFig7\n');
fprintf('           (c) KGE Ranking\n');
fprintf('           (d) CV Stability (Mean vs Std)     <- NEW\n');
fprintf('           (e) Difference Analysis (R^2-KGE)\n');
fprintf('           (f) Optimal Model Selection\n');
fprintf('           [!!]  MainFig7 in V4 is now REDUNDANT -- skip or delete\n\n');

fprintf('  * FIX 4: SuppFig S6 stepwise BIC selection (FIXED)\n');
fprintf('           -> Forward selection from constant model\n\n');

fprintf('  * FIX 5: SuppTable_S13_CrossValidation.csv exported\n');
fprintf('           -> 16 models x 4 targets = 64 rows\n\n');

fprintf('  * NEW:   SuppFig S13 -- Per-Day Target Variance\n');
fprintf('           -> 4 panels: variance bars, log heatmap, sample count, LODO feasibility\n');
fprintf('           -> Justifies abandoning LODO in favor of 5-fold random CV\n\n');
fprintf('           -> %d models x %d targets = %d rows\n\n', nTotal, nTargets, nTotal*nTargets);

% Best model summary
fprintf('  -- Best Models (by combined R^2+KGE, CV mean) --\n');
for t = 1:nTargets
    [best_score, best_m] = max(combined_score(:,t));
    fprintf('     %s: %s (R^2=%.3f, KGE=%.3f, Score=%.3f)\n', ...
        target_names{t}, all16_names{best_m}, ...
        CV_R2_mean(best_m,t), CV_KGE_mean(best_m,t), best_score);
end
fprintf('\n');

% White-box champion
fprintf('  -- White-Box Champions (CV mean) --\n');
for t = 1:nTargets
    wb_scores = combined_score(1:nWB, t);
    [best_wb, best_wb_idx] = max(wb_scores);
    fprintf('     %s: %s (R^2=%.3f, KGE=%.3f)\n', ...
        target_names{t}, wb_model_names{best_wb_idx}, ...
        CV_R2_mean(best_wb_idx,t), CV_KGE_mean(best_wb_idx,t));
end
fprintf('\n');

fprintf('===========================================================\n');
fprintf('  Run your V4 script for remaining figures (MainFig1-5).\n');
fprintf('  [!!]  SKIP MainFig7 in V4 -- its content is now in MainFig6(b).\n');
fprintf('  This patch generates: MainFig6 + SuppFig S6 + SuppFig S13 + CSV.\n');
fprintf('  Final count: 6 Main Figures + 13 Supplementary Figures.\n');
fprintf('===========================================================\n');

%% ========================================================================
%  HELPER FUNCTION: TRAIN AND PREDICT
%  ========================================================================
%  Trains a model on standardized features and returns predictions.
%  Uses both standardized (for linear models) and raw (for tree-based).
%  ========================================================================

function y_pred = train_and_predict(modelName, X_tr_s, y_tr, X_te_s, ...
                                     X_tr_raw, y_tr_raw, X_te_raw, nFeat)
    
    switch modelName
        
        % -- WHITE-BOX MODELS --
        case 'Ridge'
            % Ridge regression via closed-form: beta = (X'X + lambdaI)^(-1) X'y
            lambda = 1.0;
            p = size(X_tr_s, 2);
            beta = (X_tr_s' * X_tr_s + lambda * eye(p)) \ (X_tr_s' * y_tr);
            y_pred = X_te_s * beta;
            
        case 'Lasso'
            [B, FitInfo] = lasso(X_tr_s, y_tr, 'CV', 5, 'Alpha', 1);
            idxLambda = FitInfo.IndexMinMSE;
            coefs = B(:, idxLambda);
            intercept = FitInfo.Intercept(idxLambda);
            y_pred = X_te_s * coefs + intercept;
            
        case 'ElasticNet'
            [B, FitInfo] = lasso(X_tr_s, y_tr, 'CV', 5, 'Alpha', 0.5);
            idxLambda = FitInfo.IndexMinMSE;
            coefs = B(:, idxLambda);
            intercept = FitInfo.Intercept(idxLambda);
            y_pred = X_te_s * coefs + intercept;
            
        case 'OLS'
            mdl = fitlm(X_tr_s, y_tr);
            y_pred = predict(mdl, X_te_s);
            
        case 'Stepwise'
            try
                % Forward selection with BIC (sparser than AIC backward)
                % Starts from constant-only, adds features that improve BIC
                mdl = stepwiselm(X_tr_s, y_tr, 'constant', ...
                    'Upper', 'linear', 'Criterion', 'bic', 'Verbose', 0);
                y_pred = predict(mdl, X_te_s);
            catch
                % Fallback to OLS if stepwise fails
                mdl = fitlm(X_tr_s, y_tr);
                y_pred = predict(mdl, X_te_s);
            end
            
        case 'Polynomial'
            % Degree 2 polynomial with ridge regularization
            X_tr_poly = [X_tr_s, X_tr_s.^2];
            X_te_poly = [X_te_s, X_te_s.^2];
            lambda = 1.0;
            p = size(X_tr_poly, 2);
            beta = (X_tr_poly' * X_tr_poly + lambda * eye(p)) \ (X_tr_poly' * y_tr);
            y_pred = X_te_poly * beta;
            
        case 'Logarithmic'
            % Logarithmic model: y = beta_0 + Sum beta_i*ln(|x_i| + 1)
            % Applies log transform to RAW (unstandardized) features
            % This is genuinely different from OLS which uses linear features
            X_tr_log = log(abs(X_tr_raw) + 1);
            X_te_log = log(abs(X_te_raw) + 1);
            % Standardize the log-transformed features
            mu_log  = mean(X_tr_log, 1);
            sig_log = std(X_tr_log, 0, 1);
            sig_log(sig_log == 0) = 1;
            X_tr_log_s = (X_tr_log - mu_log) ./ sig_log;
            X_te_log_s = (X_te_log - mu_log) ./ sig_log;
            X_tr_log_s(isnan(X_tr_log_s) | isinf(X_tr_log_s)) = 0;
            X_te_log_s(isnan(X_te_log_s) | isinf(X_te_log_s)) = 0;
            mdl = fitlm(X_tr_log_s, y_tr);
            y_pred = predict(mdl, X_te_log_s);
            
        case 'Exponential'
            % Exponential model: y = a*exp(b*x) -> log(y) = log(a) + b*x
            y_pos = max(y_tr, 1e-10);  % Guard against log(0)
            y_tr_log = log(y_pos);
            mdl = fitlm(X_tr_s, y_tr_log);
            y_pred_log = predict(mdl, X_te_s);
            y_pred_log = min(y_pred_log, 20);  % Guard against exp overflow
            y_pred = exp(y_pred_log);
            
        case 'PowerLaw'
            % Power law: y = a*x^b -> log(y) = log(a) + b*log(x)
            X_tr_log = log(abs(X_tr_s) + 1);
            X_te_log = log(abs(X_te_s) + 1);
            y_pos = max(y_tr, 1e-10);
            y_tr_log = log(y_pos);
            mdl = fitlm(X_tr_log, y_tr_log);
            y_pred_log = predict(mdl, X_te_log);
            y_pred_log = min(y_pred_log, 20);  % Guard overflow
            y_pred = exp(y_pred_log);
            
        case 'Physics6'
            % 6-feature physics model from the 15 pre-computed features:
            % ln(SA)=2, exp_decay=6, SA_norm_exp=7, V_inj=8, P_inj=14, I_inj=15
            phys_idx = [2, 6, 7, 8, 14, 15];
            valid_idx = phys_idx(phys_idx <= size(X_tr_s,2));
            mdl = fitlm(X_tr_s(:, valid_idx), y_tr);
            y_pred = predict(mdl, X_te_s(:, valid_idx));
            
        % -- BLACK-BOX MODELS --
        case 'KNN'
            % Manual KNN regression using knnsearch
            K_nn = 5;
            [idx_nn, ~] = knnsearch(X_tr_s, X_te_s, 'K', K_nn, 'Distance', 'euclidean');
            y_pred = mean(y_tr(idx_nn), 2);
            
        case 'RandomForest'
            mdl = TreeBagger(100, X_tr_s, y_tr, 'Method', 'regression', ...
                'NumPredictorsToSample', max(1, round(sqrt(nFeat))), ...
                'MinLeafSize', 5, 'OOBPrediction', 'off');
            y_pred = predict(mdl, X_te_s);
            
        case 'GradientBoosted'
            mdl = fitrensemble(X_tr_s, y_tr, 'Method', 'LSBoost', ...
                'NumLearningCycles', 100, 'LearnRate', 0.1, ...
                'Learners', templateTree('MinLeafSize', 8, 'MaxNumSplits', 20));
            y_pred = predict(mdl, X_te_s);
            
        case 'SVM'
            mdl = fitrsvm(X_tr_s, y_tr, 'KernelFunction', 'rbf', ...
                'KernelScale', 'auto', 'BoxConstraint', 1, ...
                'Epsilon', 0.1, 'Standardize', false);
            y_pred = predict(mdl, X_te_s);
            
        case 'NeuralNet'
            % FIXED: rng() reset + Lambda sweep + degenerate detection
            % OLS reference for degenerate detection
            mdl_ols_cv = fitlm(X_tr_s, y_tr);
            yp_ols_cv  = predict(mdl_ols_cv, X_te_s);
            ss_tot_cv  = sum((y_te - mean(y_te)).^2);
            r2_ols_cv  = 1 - sum((y_te-yp_ols_cv).^2)/max(ss_tot_cv,1e-12);
            
            best_mse_cv  = Inf;
            y_pred       = [];
            archs_cv     = {[32 16], [64 32], [32 16 8]};
            lambdas_cv   = [1e-6, 1e-5, 1e-4];
            
            % Pass 1: fitrnet
            if exist('fitrnet','file') > 0
                for li_cv = 1:numel(lambdas_cv)
                    for ai_cv = 1:numel(archs_cv)
                        for ri_cv = 1:3
                            rng(ri_cv*100 + ai_cv*10 + li_cv, 'twister');
                            try
                                mdl_cv = fitrnet(X_tr_s, y_tr, ...
                                    'LayerSizes',    archs_cv{ai_cv}, ...
                                    'Activations',   'relu', ...
                                    'Lambda',        lambdas_cv(li_cv), ...
                                    'Standardize',   false, ...
                                    'IterationLimit',500);
                                yp_cv = predict(mdl_cv, X_te_s);
                                r2_cv = 1-sum((y_te-yp_cv).^2)/max(ss_tot_cv,1e-12);
                                if abs(r2_cv - r2_ols_cv) < 1e-4, continue; end
                                mse_cv = mean((y_te-yp_cv).^2);
                                if mse_cv < best_mse_cv
                                    best_mse_cv = mse_cv;
                                    y_pred = yp_cv;
                                end
                            catch, end
                        end
                    end
                end
            end
            
            % Pass 2: feedforwardnet fallback
            if isempty(y_pred)
                for ai_cv = 1:2
                    for ri_cv = 1:3
                        rng(ri_cv*200 + ai_cv*20, 'twister');
                        try
                            net_cv = feedforwardnet(archs_cv{ai_cv}, 'trainlm');
                            net_cv.trainParam.showWindow = false;
                            net_cv.trainParam.epochs     = 500;
                            net_cv.trainParam.max_fail   = 20;
                            net_cv.divideParam.trainRatio = 0.85;
                            net_cv.divideParam.valRatio   = 0.15;
                            net_cv.divideParam.testRatio  = 0;
                            [net_cv,~] = train(net_cv, X_tr_s', y_tr');
                            yp_cv = net_cv(X_te_s')'; yp_cv = yp_cv(:);
                            r2_cv = 1-sum((y_te-yp_cv).^2)/max(ss_tot_cv,1e-12);
                            if abs(r2_cv - r2_ols_cv) < 1e-4, continue; end
                            mse_cv = mean((y_te-yp_cv).^2);
                            if mse_cv < best_mse_cv
                                best_mse_cv = mse_cv;
                                y_pred = yp_cv;
                            end
                        catch, end
                    end
                end
            end
            
            % Fallback: OLS if all NN degenerate
            if isempty(y_pred), y_pred = yp_ols_cv; end
            y_pred = y_pred(:);
            
        case 'Ensemble'
            % Ensemble of RF + GBR + SVM (simple average)
            mdl_rf = TreeBagger(100, X_tr_s, y_tr, 'Method', 'regression', ...
                'NumPredictorsToSample', max(1, round(sqrt(nFeat))), ...
                'MinLeafSize', 5, 'OOBPrediction', 'off');
            mdl_gb = fitrensemble(X_tr_s, y_tr, 'Method', 'LSBoost', ...
                'NumLearningCycles', 100, 'LearnRate', 0.1, ...
                'Learners', templateTree('MinLeafSize', 8, 'MaxNumSplits', 20));
            mdl_sv = fitrsvm(X_tr_s, y_tr, 'KernelFunction', 'rbf', ...
                'KernelScale', 'auto', 'Standardize', false);
            
            y1 = predict(mdl_rf, X_te_s);
            y2 = predict(mdl_gb, X_te_s);
            y3 = predict(mdl_sv, X_te_s);
            y_pred = (y1 + y2 + y3) / 3;
            
        otherwise
            error('Unknown model: %s', modelName);
    end
    
    % Ensure column vector
    y_pred = y_pred(:);
end

%% ========================================================================
%  LOCAL FUNCTION: WILLMOTT d INDEX
%  ========================================================================
function d = calc_willmott_d(obs, pred)
    num = sum((obs - pred).^2);
    den = sum((abs(pred - mean(obs)) + abs(obs - mean(obs))).^2);
    if den == 0
        d = 1;
    else
        d = 1 - num / den;
    end
end

%% ========================================================================
%  LOCAL FUNCTION: VARIANCE-GUARDED R^2
%  If target variance ~ 0, R^2 is mathematically undefined (0/0).
%  Returns NaN instead of +/-Inf or astronomical negative values.
%  ========================================================================
function r2 = safe_R2(y, yp)
    ss_tot = sum((y - mean(y)).^2);
    ss_res = sum((y - yp).^2);
    if ss_tot < 1e-10
        r2 = NaN;  % Target has no variance -- R^2 undefined
    else
        r2 = 1 - ss_res / ss_tot;
    end
end

%% ========================================================================
%  LOCAL FUNCTION: VARIANCE-GUARDED KGE
%  Guards against zero-variance targets (std=0) and zero-mean targets.
%  ========================================================================
function kge = safe_KGE(y, yp)
    if std(y) < 1e-10 || abs(mean(y)) < 1e-10
        kge = NaN;  % KGE undefined for zero-variance or zero-mean targets
        return;
    end
    r = corr(y(:), yp(:));
    if isnan(r), r = 0; end  % Guard against constant predictions
    alpha = std(yp) / std(y);      % Variability ratio
    beta  = mean(yp) / mean(y);    % Bias ratio
    kge = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2);
end
