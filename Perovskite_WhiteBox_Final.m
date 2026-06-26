%% ========================================================================
%  PEROVSKITE SOLAR CELL — WHITE-BOX MODEL SUITE
%  ========================================================================
%
%  PURPOSE:  Build Ridge / Lasso / ElasticNet models to predict
%            IV curve parameters (Voc, Jsc, FF, Eff) from
%            electroluminescence spectral area and injection conditions.
%
%  INPUT:    DataFull.xlsx  →  Sheets: "Training" and "Test"
%  OUTPUT:   Equations, coefficients, figures, CSV tables
%
%  YOUR EXCEL LAYOUT (A to X):
%  ───────────────────────────────────────────────────────────
%    Col A = Day                Col J = SA_Norm        (Feature 1)
%    Col B = I_i                Col K = ln(SA)         (Feature 2)
%    Col C = V_i                Col L = SA_sq          (Feature 3)
%    Col D = Spectral_Area      Col M = Day_lin        (Feature 4)
%    Col E = Voc_Actual  ←      Col N = Day_sq         (Feature 5)
%    Col F = Jsc_Actual  ← TARGETS   Col O = exp_decay        (Feature 6)
%    Col G = FF_Actual   ←      Col P = SA_norm_exp    (Feature 7)
%    Col H = Eff_Actual  ←      Col Q = V_inj          (Feature 8)
%    Col I = Constants (SKIP)   Col R = exp_V_over_Vt  (Feature 9)
%                               Col S = Day_over_SA    (Feature 10)
%                               Col T = inv_V          (Feature 11)
%                               Col U = I_sq           (Feature 12)
%                               Col V = SA_over_V      (Feature 13)
%                               Col W = P_inj          (Feature 14)
%                               Col X = I_inj          (Feature 15)
%
%  NOTE: Training sheet has 28 columns (4 extra beyond X → ignored)
%        Test sheet has 24 columns (A through X → all used)
%        Column I header is "15" (a number) which breaks MATLAB
%        header detection → we use readmatrix() and clean NaN rows.
%
%  AUTHOR:   JK — IISc Bengaluru / CPRI ERED
%  FOR:      Nature Energy Publication
%  ========================================================================

clc; clear; close all;
rng(42, 'twister');

fprintf('╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  PEROVSKITE WHITE-BOX MODEL SUITE                            ║\n');
fprintf('║  Ridge | Lasso | ElasticNet                                  ║\n');
fprintf('║  EL Spectral Area → IV Curve Prediction                     ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 1: FILE PATH — CHANGE THIS TO YOUR LOCATION
%  ════════════════════════════════════════════════════════════════════════

filepath = 'F:\OneDrive - Indian Institute of Science\jkpython\Spectra\DataFull.xlsx';
if ~isfile(filepath)
    filepath = 'C:\Users\HP\OneDrive - Indian Institute of Science\jkpython\Spectra\DataFull.xlsx';
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 2: READ DATA
%  ════════════════════════════════════════════════════════════════════════
%
%  WHY readmatrix()?
%  Your column I header is "15" (a number, not text). This confuses
%  readtable() into reading ALL headers as Var1, Var2, ... → then
%  name-based column matching fails → everything becomes NaN.
%
%  readmatrix() reads ONLY numbers. Text cells → NaN. Then we clean
%  NaN rows (which are the header row and any blank rows).
%  ════════════════════════════════════════════════════════════════════════

fprintf('── Reading Excel file ─────────────────────────────────────────\n');
fprintf('   %s\n\n', filepath);

% Read both sheets as pure numeric matrices
M_train_full = readmatrix(filepath, 'Sheet', 'Training');
M_test_full  = readmatrix(filepath, 'Sheet', 'Test');

fprintf('   Raw Training matrix: %d rows × %d columns\n', size(M_train_full));
fprintf('   Raw Test matrix:     %d rows × %d columns\n\n', size(M_test_full));

% ─── CLEAN: Remove rows where Day (column 1) is NaN ───
% Why? The header row has "Day" (text) → readmatrix converts to NaN.
% Any blank rows also produce NaN. Real Day values are always 1-15.
ok_train = ~isnan(M_train_full(:, 1));
ok_test  = ~isnan(M_test_full(:, 1));

M_train = M_train_full(ok_train, :);
M_test  = M_test_full(ok_test, :);

fprintf('   After removing NaN rows:\n');
fprintf('   Training: %d rows (removed %d header/blank rows)\n', size(M_train,1), sum(~ok_train));
fprintf('   Test:     %d rows (removed %d header/blank rows)\n\n', size(M_test,1), sum(~ok_test));

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 3: EXTRACT COLUMNS BY POSITION
%  ════════════════════════════════════════════════════════════════════════
%
%  Column positions confirmed from v2 diagnostic:
%     Col 1  [1 — 15]        = Day
%     Col 2  [1 — 150]       = I_i
%     Col 3  [1.2 — 6.2]     = V_i
%     Col 4  [0.02 — 1081]   = Spectral_Area
%     Col 5  [0.80 — 1.11]   = Voc_Actual      ← TARGET
%     Col 6  [2.66 — 22.96]  = Jsc_Actual      ← TARGET
%     Col 7  [0.17 — 0.78]   = FF_Actual       ← TARGET
%     Col 8  [1.04 — 15.58]  = Eff_Actual      ← TARGET
%     Col 9  (mostly NaN)    = Constants        ← SKIP
%     Col 10 [0 — 1]         = SA_Norm          ← Feature 1
%     Col 11 [-3.5 — 7.0]    = ln(SA)           ← Feature 2
%     Col 12 [0 — 1]         = SA_sq            ← Feature 3
%     Col 13 [0.067 — 1]     = Day_lin          ← Feature 4
%     Col 14 [0.004 — 1]     = Day_sq           ← Feature 5
%     Col 15 [0.05 — 0.82]   = exp_decay        ← Feature 6
%     Col 16 [0 — 0.82]      = SA_norm_exp      ← Feature 7
%     Col 17 [0.19 — 1]      = V_inj            ← Feature 8
%     Col 18 [3.17 — 388]    = exp_V_over_Vt    ← Feature 9
%     Col 19 [0.001 — 333]   = Day_over_SA      ← Feature 10
%     Col 20 [1.0 — 5.1]     = inv_V            ← Feature 11
%     Col 21 [0 — 1]         = I_sq             ← Feature 12
%     Col 22 [0 — 2.87]      = SA_over_V        ← Feature 13
%     Col 23 [0.001 — 0.645] = P_inj            ← Feature 14
%     Col 24 [0.007 — 1]     = I_inj            ← Feature 15
%     Col 25-28               = EXTRA → IGNORE
%  ════════════════════════════════════════════════════════════════════════

% Targets: columns 5, 6, 7, 8
Y_train = M_train(:, [5, 6, 7, 8]);
Y_test  = M_test(:,  [5, 6, 7, 8]);

% Features: columns 10 through 24
X_train_raw = M_train(:, 10:24);
X_test_raw  = M_test(:,  10:24);

% Raw inputs (Day, I_i, V_i, SA) for reference in outputs
Raw_train = M_train(:, 1:4);
Raw_test  = M_test(:,  1:4);

% Names
target_names  = {'Voc', 'Jsc', 'FF', 'Eff'};
target_units  = {'V', 'mA/cm^2', '', '%'};
feature_names = {'SA_Norm','ln_SA','SA_sq', ...
                 'Day_lin','Day_sq','exp_decay','SA_norm_exp', ...
                 'V_inj','exp_V_over_Vt','Day_over_SA', ...
                 'inv_V','I_sq','SA_over_V','P_inj','I_inj'};

% Kernel membership (which features belong to which physics kernel)
%   Geometry (Φ_geo):  features 1-3   → area-dependent defect scaling
%   Aging (Ω_age):     features 4-7,10 → time-dependent degradation
%   Injection (Ψ_inj): features 8,9,11-15 → voltage/current losses
idx_geo = [1, 2, 3];
idx_age = [4, 5, 6, 7, 10];
idx_inj = [8, 9, 11, 12, 13, 14, 15];

nTrain = size(X_train_raw, 1);
nTest  = size(X_test_raw, 1);
nFeat  = 15;

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 4: CLEAN ANY REMAINING NaN IN FEATURES/TARGETS
%  ════════════════════════════════════════════════════════════════════════

% Remove rows where ANY feature or ANY target is NaN
ok_tr = all(~isnan(X_train_raw), 2) & all(~isnan(Y_train), 2);
ok_te = all(~isnan(X_test_raw), 2)  & all(~isnan(Y_test), 2);

X_train_raw = X_train_raw(ok_tr, :);  Y_train = Y_train(ok_tr, :);  Raw_train = Raw_train(ok_tr, :);
X_test_raw  = X_test_raw(ok_te, :);   Y_test  = Y_test(ok_te, :);   Raw_test  = Raw_test(ok_te, :);

nTrain = size(X_train_raw, 1);
nTest  = size(X_test_raw, 1);

fprintf('   Clean data: %d train, %d test, %d features, 4 targets\n\n', nTrain, nTest, nFeat);

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 5: VERIFICATION — CONFIRM COLUMN MAPPING IS CORRECT
%  ════════════════════════════════════════════════════════════════════════

fprintf('── VERIFICATION: Check these ranges match your Excel file ────\n\n');

fprintf('   TARGETS:                    Min        Max       Mean\n');
fprintf('   ─────────────────────────────────────────────────────\n');
for t = 1:4
    fprintf('   %-8s (col %d):     %8.3f  %8.3f  %8.3f\n', ...
        target_names{t}, t+4, min(Y_train(:,t)), max(Y_train(:,t)), mean(Y_train(:,t)));
end

fprintf('\n   FEATURES:                   Min        Max       Mean\n');
fprintf('   ─────────────────────────────────────────────────────\n');
for f = 1:nFeat
    fprintf('   F%02d %-14s (col %2d): %8.4f  %8.4f  %8.4f\n', ...
        f, feature_names{f}, f+9, min(X_train_raw(:,f)), max(X_train_raw(:,f)), mean(X_train_raw(:,f)));
end

fprintf('\n   ✓ If ranges look correct, the column mapping is right.\n');
fprintf('   ✗ If ranges look wrong, check column positions in Section 3.\n\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 6: STANDARDIZE FEATURES
%  ════════════════════════════════════════════════════════════════════════
%
%  Z-score: x_std = (x - mean) / std
%  CRITICAL: Use TRAINING mean/std for BOTH train and test (no leakage)
%  ════════════════════════════════════════════════════════════════════════

mu_train    = mean(X_train_raw, 1);     % 1×15 means
sigma_train = std(X_train_raw, 0, 1);   % 1×15 stds
sigma_train(sigma_train < 1e-10) = 1;   % avoid /0 for constant features

X_train = (X_train_raw - mu_train) ./ sigma_train;
X_test  = (X_test_raw  - mu_train) ./ sigma_train;

fprintf('── Features standardized (z-score, training statistics) ──────\n\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 7: HYPERPARAMETER CONFIGURATION
%  ════════════════════════════════════════════════════════════════════════

lambda_grid = logspace(-6, 2, 200);   % 200 values from 1e-6 to 100
alpha_grid  = 0.05:0.05:0.95;        % 19 values for ElasticNet mixing
K_folds     = 5;                      % Cross-validation folds
nBoot       = 200;                    % Bootstrap resamples

fprintf('   Lambda grid:  %d values [%.0e — %.0e]\n', numel(lambda_grid), lambda_grid(1), lambda_grid(end));
fprintf('   Alpha grid:   %d values [%.2f — %.2f]\n', numel(alpha_grid), alpha_grid(1), alpha_grid(end));
fprintf('   CV folds:     %d\n', K_folds);
fprintf('   Bootstrap:    %d resamples\n\n', nBoot);

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 8: TRAIN ALL MODELS
%  ════════════════════════════════════════════════════════════════════════
%
%  MATLAB lasso() function:
%    [B, FitInfo] = lasso(X, y, 'Alpha', a, 'Lambda', lambdas, 'CV', k)
%
%    Alpha = 0    → pure Ridge (L2)     [MATLAB needs 1e-4, not 0]
%    Alpha = 1    → pure Lasso (L1)
%    Alpha ∈(0,1) → ElasticNet mix
%
%    Lambda = regularization strength
%
%  We find optimal Lambda by 5-fold CV for each model.
%  For ElasticNet, we also find optimal Alpha by grid search.
%  ════════════════════════════════════════════════════════════════════════

fprintf('╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  TRAINING 3 MODELS × 4 TARGETS = 12 FITS                    ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n');

model_names = {'Ridge', 'Lasso', 'ElasticNet'};

% Storage for all results
ALL = struct();

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    fprintf('\n  ── %s (%s) ────────────────────────────────────────────\n', ...
        target_names{t}, target_units{t});
    fprintf('     Train: mean=%.4f  std=%.4f  [%.3f, %.3f]\n', ...
        mean(y_tr), std(y_tr), min(y_tr), max(y_tr));
    
    for m = 1:3
        
        % ─────────────────────────────────────────────────────────
        % TRAIN MODEL
        % ─────────────────────────────────────────────────────────
        switch m
            case 1  % RIDGE: Alpha ≈ 0 (pure L2 penalty)
                [B, FI] = lasso(X_train, y_tr, ...
                    'Alpha', 1e-4, ...
                    'Lambda', lambda_grid, ...
                    'CV', K_folds, ...
                    'Standardize', false);
                
                alpha_opt  = 1e-4;
                lambda_opt = FI.LambdaMinMSE;
                coefs      = B(:, FI.IndexMinMSE);
                intercept  = FI.Intercept(FI.IndexMinMSE);
                cv_mse     = FI.MSE(FI.IndexMinMSE);
                
            case 2  % LASSO: Alpha = 1 (pure L1 penalty)
                [B, FI] = lasso(X_train, y_tr, ...
                    'Alpha', 1.0, ...
                    'Lambda', lambda_grid, ...
                    'CV', K_folds, ...
                    'Standardize', false);
                
                alpha_opt  = 1.0;
                lambda_opt = FI.LambdaMinMSE;
                coefs      = B(:, FI.IndexMinMSE);
                intercept  = FI.Intercept(FI.IndexMinMSE);
                cv_mse     = FI.MSE(FI.IndexMinMSE);
                
            case 3  % ELASTICNET: Alpha + Lambda both optimized
                best_mse = Inf;
                for ai = 1:numel(alpha_grid)
                    [B_en, FI_en] = lasso(X_train, y_tr, ...
                        'Alpha', alpha_grid(ai), ...
                        'Lambda', lambda_grid, ...
                        'CV', K_folds, ...
                        'Standardize', false);
                    
                    this_mse = FI_en.MSE(FI_en.IndexMinMSE);
                    if this_mse < best_mse
                        best_mse    = this_mse;
                        alpha_opt   = alpha_grid(ai);
                        lambda_opt  = FI_en.LambdaMinMSE;
                        coefs       = B_en(:, FI_en.IndexMinMSE);
                        intercept   = FI_en.Intercept(FI_en.IndexMinMSE);
                        cv_mse      = best_mse;
                    end
                end
        end
        
        % ─────────────────────────────────────────────────────────
        % PREDICT (train + test)
        % ─────────────────────────────────────────────────────────
        y_hat_tr = X_train * coefs + intercept;
        y_hat_te = X_test  * coefs + intercept;
        
        % ─────────────────────────────────────────────────────────
        % COMPUTE ALL ERROR METRICS
        % ─────────────────────────────────────────────────────────
        met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
        met_te = calc_metrics(y_te, y_hat_te, nFeat);
        
        % ─────────────────────────────────────────────────────────
        % KERNEL STRENGTH ANALYSIS
        % ─────────────────────────────────────────────────────────
        ac = abs(coefs);
        k_geo = sum(ac(idx_geo));
        k_age = sum(ac(idx_age));
        k_inj = sum(ac(idx_inj));
        ratio = k_age / max(k_geo, 1e-10);
        
        if ratio > 1
            diag_str = 'Stability Limited';
        else
            diag_str = 'Scalability Limited';
        end
        
        % ─────────────────────────────────────────────────────────
        % STORE
        % ─────────────────────────────────────────────────────────
        S = struct();
        S.alpha       = alpha_opt;
        S.lambda      = lambda_opt;
        S.cv_mse      = cv_mse;
        S.coefs       = coefs;
        S.intercept   = intercept;
        S.pred_train  = y_hat_tr;
        S.pred_test   = y_hat_te;
        S.resid_train = y_tr - y_hat_tr;
        S.resid_test  = y_te - y_hat_te;
        S.met_train   = met_tr;
        S.met_test    = met_te;
        S.k_geo       = k_geo;
        S.k_age       = k_age;
        S.k_inj       = k_inj;
        S.ratio       = ratio;
        S.diagnosis   = diag_str;
        
        ALL.(target_names{t}).(model_names{m}) = S;
        
        % Print summary
        n_zero = sum(ac < 1e-10);
        fprintf('     %-10s  α=%.4f  λ=%.6f  │  TEST: R²=%.4f  d=%.4f  RMSE=%.4f  MAPE=%.1f%%  │  %s (%.2f)\n', ...
            model_names{m}, alpha_opt, lambda_opt, ...
            met_te.R2, met_te.d, met_te.RMSE, met_te.MAPE, ...
            diag_str, ratio);
    end
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 9: BOOTSTRAP STABILITY OF ELASTICNET ALPHA
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  BOOTSTRAP: %d resamples per target                         ║\n', nBoot);
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

alpha_boot = NaN(nBoot, 4);
a_coarse = 0.05:0.10:0.95;    % 10 values (fast)
l_coarse = logspace(-4, 1, 50); % 50 values (fast)

for t = 1:4
    y_tr = Y_train(:, t);
    fprintf('   %s: bootstrapping', target_names{t});
    
    for b = 1:nBoot
        idx = randsample(nTrain, nTrain, true);
        Xb = X_train(idx,:);
        yb = y_tr(idx);
        
        best = Inf;
        for ai = 1:numel(a_coarse)
            try
                [~, FI] = lasso(Xb, yb, 'Alpha', a_coarse(ai), ...
                    'Lambda', l_coarse, 'CV', 3, 'Standardize', false);
                if FI.MSE(FI.IndexMinMSE) < best
                    best = FI.MSE(FI.IndexMinMSE);
                    alpha_boot(b, t) = a_coarse(ai);
                end
            catch
                continue;
            end
        end
        
        if mod(b, 50) == 0, fprintf('.'); end
    end
    
    fprintf(' α = %.2f ± %.2f  (95%%CI=[%.2f, %.2f])\n', ...
        mean(alpha_boot(:,t),'omitnan'), std(alpha_boot(:,t),'omitnan'), ...
        prctile(alpha_boot(:,t), 2.5), prctile(alpha_boot(:,t), 97.5));
    
    ALL.(target_names{t}).boot_alpha = alpha_boot(:, t);
end

fprintf('   Consensus α = %.2f\n', median(median(alpha_boot, 1, 'omitnan')));

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 10: RESULTS TABLES — PRINTED TO COMMAND WINDOW
%  ════════════════════════════════════════════════════════════════════════

% ═══════ TABLE 1: Test Performance ═══════
fprintf('\n\n');
fprintf('╔══════════════════════════════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║  TABLE 1: TEST SET PERFORMANCE                                                                        ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('  %-5s %-10s %7s %8s %7s %7s %7s %7s %7s %7s %7s %7s  %-16s\n', ...
    'Tgt','Model','Alpha','Lambda','R²','AdjR²','RMSE','MAE','MAPE%','d','KGE','r','Diagnosis');
fprintf('  %s\n', repmat('─', 1, 110));

for t = 1:4
    for m = 1:3
        S = ALL.(target_names{t}).(model_names{m});
        M = S.met_test;
        fprintf('  %-5s %-10s %7.4f %8.6f %7.4f %7.4f %7.4f %7.4f %7.1f %7.4f %7.4f %7.4f  %-16s\n', ...
            target_names{t}, model_names{m}, S.alpha, S.lambda, ...
            M.R2, M.AdjR2, M.RMSE, M.MAE, M.MAPE, M.d, M.KGE, M.r, S.diagnosis);
    end
    fprintf('  %s\n', repmat('─', 1, 110));
end

% ═══════ TABLE 2: Training Performance ═══════
fprintf('\n');
fprintf('╔══════════════════════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║  TABLE 2: TRAINING SET PERFORMANCE                                                             ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('  %-5s %-10s %7s %7s %7s %7s %7s %7s %7s %7s\n', ...
    'Tgt','Model','R²','AdjR²','RMSE','MAE','MAPE%','d','KGE','r');
fprintf('  %s\n', repmat('─', 1, 85));

for t = 1:4
    for m = 1:3
        S = ALL.(target_names{t}).(model_names{m});
        M = S.met_train;
        fprintf('  %-5s %-10s %7.4f %7.4f %7.4f %7.4f %7.1f %7.4f %7.4f %7.4f\n', ...
            target_names{t}, model_names{m}, ...
            M.R2, M.AdjR2, M.RMSE, M.MAE, M.MAPE, M.d, M.KGE, M.r);
    end
    fprintf('  %s\n', repmat('─', 1, 85));
end

% ═══════ TABLE 3: Kernel Strengths ═══════
fprintf('\n');
fprintf('╔═══════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║  TABLE 3: KERNEL STRENGTH ANALYSIS                                       ║\n');
fprintf('╠═══════════════════════════════════════════════════════════════════════════╣\n');
fprintf('  %-5s %-10s %10s %10s %10s %8s  %-16s\n', ...
    'Tgt','Model','Geo','Age','Inj','Ratio','Diagnosis');
fprintf('  %s\n', repmat('─', 1, 75));

for t = 1:4
    for m = 1:3
        S = ALL.(target_names{t}).(model_names{m});
        fprintf('  %-5s %-10s %10.4f %10.4f %10.4f %8.2f  %-16s\n', ...
            target_names{t}, model_names{m}, ...
            S.k_geo, S.k_age, S.k_inj, S.ratio, S.diagnosis);
    end
    fprintf('  %s\n', repmat('─', 1, 75));
end

% ═══════ TABLE 4: Coefficients ═══════
fprintf('\n');
fprintf('╔═══════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║  TABLE 4: ELASTICNET COEFFICIENTS (for building prediction equations)             ║\n');
fprintf('╠═══════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('  %-15s %4s %+12s %+12s %+12s %+12s\n', 'Feature','Kern','Voc','Jsc','FF','Eff');
fprintf('  %s\n', repmat('─', 1, 70));

fprintf('  %-15s %4s', 'Intercept', '—');
for t = 1:4
    fprintf(' %+12.6f', ALL.(target_names{t}).ElasticNet.intercept);
end
fprintf('\n');

for f = 1:nFeat
    if ismember(f, idx_geo), kn = 'GEO';
    elseif ismember(f, idx_age), kn = 'AGE';
    else, kn = 'INJ';
    end
    fprintf('  %-15s %4s', feature_names{f}, kn);
    for t = 1:4
        fprintf(' %+12.6f', ALL.(target_names{t}).ElasticNet.coefs(f));
    end
    fprintf('\n');
end

% Also print Ridge and Lasso for completeness
for m = [1, 2]
    fprintf('\n  ── %s COEFFICIENTS ──\n', upper(model_names{m}));
    fprintf('  %-15s %4s %+12s %+12s %+12s %+12s\n', 'Feature','Kern','Voc','Jsc','FF','Eff');
    fprintf('  %s\n', repmat('─', 1, 70));
    fprintf('  %-15s %4s', 'Intercept', '—');
    for t = 1:4, fprintf(' %+12.6f', ALL.(target_names{t}).(model_names{m}).intercept); end
    fprintf('\n');
    for f = 1:nFeat
        if ismember(f, idx_geo), kn = 'GEO'; elseif ismember(f, idx_age), kn = 'AGE'; else, kn = 'INJ'; end
        fprintf('  %-15s %4s', feature_names{f}, kn);
        for t = 1:4, fprintf(' %+12.6f', ALL.(target_names{t}).(model_names{m}).coefs(f)); end
        fprintf('\n');
    end
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 11: SYMBOLIC EQUATIONS
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  EQUATIONS (ElasticNet — standardized features)               ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n');

fid = fopen('Symbolic_Equations.txt', 'w');

for m = 1:3
    fprintf(fid, '═══ %s EQUATIONS (standardized features) ═══\n\n', upper(model_names{m}));
    fprintf(fid, 'How to use: standardize each feature x_i as (x_i - mu_i) / sigma_i\n');
    fprintf(fid, 'using the mu and sigma values at the bottom of this file.\n\n');
    
    for t = 1:4
        S = ALL.(target_names{t}).(model_names{m});
        eq = sprintf('%s_Pred = %.6f', target_names{t}, S.intercept);
        for f = 1:nFeat
            c = S.coefs(f);
            if abs(c) > 1e-10
                if c > 0, eq = [eq, sprintf(' + %.6f*%s', c, feature_names{f})];
                else,      eq = [eq, sprintf(' - %.6f*%s', abs(c), feature_names{f})];
                end
            end
        end
        fprintf(fid, '  %s\n\n', eq);
        if m == 3, fprintf('\n  %s\n', eq); end   % print ElasticNet to console
    end
    fprintf(fid, '\n');
end

% RAW-SCALE equations (no standardization needed)
fprintf(fid, '\n═══ RAW-SCALE EQUATIONS (ElasticNet — apply directly to features) ═══\n\n');
fprintf(fid, 'No standardization needed. Plug raw feature values directly.\n\n');

for t = 1:4
    S = ALL.(target_names{t}).ElasticNet;
    % Convert: y = b0 + sum(bi*(xi-mu_i)/sigma_i) → y = b0' + sum(bi'*xi)
    c_raw = S.coefs ./ sigma_train';
    b0_raw = S.intercept - sum(S.coefs .* mu_train' ./ sigma_train');
    
    eq = sprintf('%s_Pred = %.8f', target_names{t}, b0_raw);
    for f = 1:nFeat
        c = c_raw(f);
        if abs(c) > 1e-10
            if c > 0, eq = [eq, sprintf(' + %.8f*%s', c, feature_names{f})];
            else,      eq = [eq, sprintf(' - %.8f*%s', abs(c), feature_names{f})];
            end
        end
    end
    fprintf(fid, '  %s\n\n', eq);
end

% Standardization parameters
fprintf(fid, '\n═══ STANDARDIZATION PARAMETERS ═══\n\n');
fprintf(fid, '%-15s %+14s %14s\n', 'Feature', 'Mean (mu)', 'Std (sigma)');
for f = 1:nFeat
    fprintf(fid, '%-15s %+14.8f %14.8f\n', feature_names{f}, mu_train(f), sigma_train(f));
end

% Feature definitions
fprintf(fid, '\n═══ FEATURE DEFINITIONS ═══\n\n');
fprintf(fid, 'Constants: Day_max=15, I_max=150, V_max=6.2, SA_max=1081.01, eps=0.01, tau=5, Vt=1.04\n\n');
fprintf(fid, 'SA_Norm       = SA / 1081.01\n');
fprintf(fid, 'ln_SA         = ln(max(SA, 0.01))\n');
fprintf(fid, 'SA_sq         = (SA / 1081.01)^2\n');
fprintf(fid, 'Day_lin       = Day / 15\n');
fprintf(fid, 'Day_sq        = (Day / 15)^2\n');
fprintf(fid, 'exp_decay     = exp(-Day / 5)\n');
fprintf(fid, 'SA_norm_exp   = (SA / 1081.01) * exp(-Day / 5)\n');
fprintf(fid, 'V_inj         = V / 6.2\n');
fprintf(fid, 'exp_V_over_Vt = exp(V / 1.04) / max_value_in_training\n');
fprintf(fid, 'Day_over_SA   = (Day / 15) / (SA / 1081.01 + 0.01)\n');
fprintf(fid, 'inv_V         = (1/max(V, 0.01)) / max_value_in_training\n');
fprintf(fid, 'I_sq          = (I / 150)^2\n');
fprintf(fid, 'SA_over_V     = (SA / 1081.01) / (V / 6.2 + 0.01)\n');
fprintf(fid, 'P_inj         = (V / 6.2) * (I / 150)\n');
fprintf(fid, 'I_inj         = I / 150\n');

fclose(fid);
fprintf('\n\n  ✓ Symbolic_Equations.txt saved\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 12: EXPORT CSV TABLES
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n── Exporting CSV files ─────────────────────────────────────\n');

% CSV 1: All performance metrics (train + test)
fid = fopen('Table_Performance.csv', 'w');
fprintf(fid, 'Target,Model,Alpha,Lambda,Split,R2,Adj_R2,RMSE,MAE,MAPE,Willmott_d,NSE,KGE,Pearson_r,Bias,SI,NRMSE\n');
for t = 1:4
    for m = 1:3
        S = ALL.(target_names{t}).(model_names{m});
        for sp = {'train','test'}
            if strcmp(sp{1},'train'), M = S.met_train; else, M = S.met_test; end
            fprintf(fid, '%s,%s,%.6f,%.6f,%s,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n', ...
                target_names{t}, model_names{m}, S.alpha, S.lambda, sp{1}, ...
                M.R2, M.AdjR2, M.RMSE, M.MAE, M.MAPE, M.d, M.NSE, M.KGE, M.r, M.Bias, M.SI, M.NRMSE);
        end
    end
end
fclose(fid);
fprintf('   ✓ Table_Performance.csv\n');

% CSV 2: All coefficients
fid = fopen('Table_Coefficients.csv', 'w');
fprintf(fid, 'Feature,Kernel');
for t = 1:4, for m = 1:3, fprintf(fid, ',%s_%s', target_names{t}, model_names{m}); end; end
fprintf(fid, '\nIntercept,—');
for t = 1:4, for m = 1:3, fprintf(fid, ',%.10f', ALL.(target_names{t}).(model_names{m}).intercept); end; end
fprintf(fid, '\n');
for f = 1:nFeat
    if ismember(f, idx_geo), kn = 'Geometry'; elseif ismember(f, idx_age), kn = 'Aging'; else, kn = 'Injection'; end
    fprintf(fid, '%s,%s', feature_names{f}, kn);
    for t = 1:4, for m = 1:3, fprintf(fid, ',%.10f', ALL.(target_names{t}).(model_names{m}).coefs(f)); end; end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_Coefficients.csv\n');

% CSV 3: Kernel strengths
fid = fopen('Table_Kernels.csv', 'w');
fprintf(fid, 'Target,Model,K_Geo,K_Age,K_Inj,Ratio_Age_Geo,Diagnosis\n');
for t = 1:4, for m = 1:3
    S = ALL.(target_names{t}).(model_names{m});
    fprintf(fid, '%s,%s,%.8f,%.8f,%.8f,%.4f,%s\n', target_names{t}, model_names{m}, S.k_geo, S.k_age, S.k_inj, S.ratio, S.diagnosis);
end; end
fclose(fid);
fprintf('   ✓ Table_Kernels.csv\n');

% CSV 4: Bootstrap
fid = fopen('Table_Bootstrap.csv', 'w');
fprintf(fid, 'Target,CV_Alpha,Boot_Mean,Boot_SD,Boot_Median,CI_2.5,CI_97.5\n');
for t = 1:4
    ab = alpha_boot(:,t);
    fprintf(fid, '%s,%.2f,%.4f,%.4f,%.4f,%.4f,%.4f\n', target_names{t}, ...
        ALL.(target_names{t}).ElasticNet.alpha, ...
        mean(ab,'omitnan'), std(ab,'omitnan'), median(ab,'omitnan'), prctile(ab,2.5), prctile(ab,97.5));
end
fclose(fid);
fprintf('   ✓ Table_Bootstrap.csv\n');

% CSV 5: Test predictions (with raw inputs for traceability)
fid = fopen('Table_Predictions_Test.csv', 'w');
fprintf(fid, 'Row,Day,I_i,V_i,Spectral_Area');
for t = 1:4
    fprintf(fid, ',%s_Actual', target_names{t});
    for m = 1:3, fprintf(fid, ',%s_%s_Pred', target_names{t}, model_names{m}); end
end
fprintf(fid, '\n');
for i = 1:nTest
    fprintf(fid, '%d,%.1f,%.1f,%.2f,%.4f', i, Raw_test(i,1), Raw_test(i,2), Raw_test(i,3), Raw_test(i,4));
    for t = 1:4
        fprintf(fid, ',%.6f', Y_test(i,t));
        for m = 1:3, fprintf(fid, ',%.6f', ALL.(target_names{t}).(model_names{m}).pred_test(i)); end
    end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_Predictions_Test.csv\n');

% CSV 6: Residuals
fid = fopen('Table_Residuals_Test.csv', 'w');
fprintf(fid, 'Row');
for t = 1:4, for m = 1:3, fprintf(fid, ',%s_%s_Resid', target_names{t}, model_names{m}); end; end
fprintf(fid, '\n');
for i = 1:nTest
    fprintf(fid, '%d', i);
    for t = 1:4, for m = 1:3, fprintf(fid, ',%.6f', ALL.(target_names{t}).(model_names{m}).resid_test(i)); end; end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_Residuals_Test.csv\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 13: FIGURES (8 publication-quality figures at 300 DPI)
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n── Generating figures ──────────────────────────────────────\n');

cm = [0.00 0.47 0.71; 0.90 0.22 0.28; 0.17 0.62 0.56];      % model colors (R/L/EN)
ct = [0.00 0.47 0.71; 0.90 0.22 0.28; 0.17 0.62 0.56; 0.96 0.64 0.38]; % target colors

% Fig 1: Performance bars (R², d, MAPE, KGE)
f1 = figure('Position',[100 100 1200 350],'Color','w');
mf = {'R2','d','MAPE','KGE'}; ml = {'R^2','Willmott d','MAPE (%)','KGE'};
for mi = 1:4
    subplot(1,4,mi);
    v = NaN(4,3);
    for t = 1:4, for m = 1:3, v(t,m) = ALL.(target_names{t}).(model_names{m}).met_test.(mf{mi}); end; end
    b = bar(v,0.8); for m = 1:3, b(m).FaceColor='flat'; b(m).CData=repmat(cm(m,:),4,1); end
    set(gca,'XTickLabel',target_names,'Box','off'); ylabel(ml{mi},'FontWeight','bold');
    title(ml{mi},'FontWeight','bold');
    if mi==1, legend(model_names,'Location','best','FontSize',7); end
end
sgtitle('Fig 1: Test Performance','FontWeight','bold');
exportgraphics(f1,'Fig1_Performance.png','Resolution',300);
fprintf('   ✓ Fig1_Performance.png\n');

% Fig 2: Measured vs Predicted (3 models × 4 targets)
f2 = figure('Position',[50 50 1300 950],'Color','w');
for t = 1:4, for m = 1:3
    subplot(3,4,(m-1)*4+t);
    S = ALL.(target_names{t}).(model_names{m});
    scatter(Y_test(:,t), S.pred_test, 25, cm(m,:), 'filled', 'MarkerFaceAlpha', 0.6);
    hold on;
    lims = [min([Y_test(:,t); S.pred_test])*0.9, max([Y_test(:,t); S.pred_test])*1.1];
    plot(lims, lims, 'k--', 'LineWidth', 1.2); xlim(lims); ylim(lims); hold off;
    text(0.05, 0.95, sprintf('R²=%.3f\nd=%.3f\nMAE=%.3f', S.met_test.R2, S.met_test.d, S.met_test.MAE), ...
        'Units','normalized','VerticalAlignment','top','FontSize',7,'BackgroundColor',[1 1 1 0.85]);
    if m==1, title(sprintf('%s (%s)',target_names{t},target_units{t}),'FontWeight','bold'); end
    if t==1, ylabel(sprintf('%s — Predicted',model_names{m}),'FontWeight','bold'); end
    if m==3, xlabel('Measured','FontWeight','bold'); end
    set(gca,'Box','off');
end; end
sgtitle('Fig 2: Measured vs Predicted (Test Set)','FontWeight','bold');
exportgraphics(f2,'Fig2_Measured_vs_Predicted.png','Resolution',300);
fprintf('   ✓ Fig2_Measured_vs_Predicted.png\n');

% Fig 3: Coefficient Heatmaps
f3 = figure('Position',[100 100 1400 500],'Color','w');
for m = 1:3
    subplot(1,3,m);
    cmat = NaN(nFeat,4);
    for t = 1:4, cmat(:,t) = ALL.(target_names{t}).(model_names{m}).coefs; end
    imagesc(cmat); colormap(gca, redblue_cmap(256));
    mx = max(abs(cmat(:))); if mx>0, caxis([-mx mx]); end
    colorbar; set(gca,'YTick',1:nFeat,'YTickLabel',feature_names,'FontSize',7,'XTick',1:4,'XTickLabel',target_names);
    title(model_names{m},'FontWeight','bold','FontSize',12);
    hold on; yline(3.5,'k-','LineWidth',2.5); yline(7.5,'k-','LineWidth',2.5); hold off;
end
sgtitle('Fig 3: Coefficient Heatmaps','FontWeight','bold');
exportgraphics(f3,'Fig3_Heatmaps.png','Resolution',300);
fprintf('   ✓ Fig3_Heatmaps.png\n');

% Fig 4: Kernel Strength bars
f4 = figure('Position',[100 100 1100 800],'Color','w');
for t = 1:4
    subplot(2,2,t);
    v = NaN(3,3);
    for m = 1:3
        S = ALL.(target_names{t}).(model_names{m});
        v(:,m) = [S.k_geo; S.k_age; S.k_inj];
    end
    b = bar(v,0.8); for m = 1:3, b(m).FaceColor='flat'; b(m).CData=repmat(cm(m,:),3,1); end
    set(gca,'XTickLabel',{'Geometry','Aging','Injection'},'Box','off');
    ylabel('Kernel Strength','FontWeight','bold');
    title(sprintf('%s (ratio=%.2f)',target_names{t},ALL.(target_names{t}).ElasticNet.ratio),'FontWeight','bold');
    if t==1, legend(model_names,'Location','best','FontSize',8); end
end
sgtitle('Fig 4: Kernel Strength','FontWeight','bold');
exportgraphics(f4,'Fig4_Kernel_Strength.png','Resolution',300);
fprintf('   ✓ Fig4_Kernel_Strength.png\n');

% Fig 5: Diagnostic Matrix
f5 = figure('Position',[100 100 800 650],'Color','w');
mk = {'o','s','d'};
hold on;
for m = 1:3, for t = 1:4
    S = ALL.(target_names{t}).(model_names{m});
    scatter(S.k_geo, S.k_age, 120, ct(t,:), mk{m}, 'filled', 'MarkerEdgeColor','k','LineWidth',1.2);
end; end
mx = max(cellfun(@(tn) max(cellfun(@(mn) ALL.(tn).(mn).k_age, model_names)), target_names))*1.15;
plot([0 mx],[0 mx],'k--','LineWidth',1.2);
fill([0 mx mx 0],[0 mx mx*2 mx*2],[0.9 0.2 0.3],'FaceAlpha',0.04,'EdgeColor','none');
xlabel('\alpha_{geo} (Geometry)','FontWeight','bold','FontSize',12);
ylabel('\alpha_{age} (Aging)','FontWeight','bold','FontSize',12);
title('Diagnostic Matrix','FontWeight','bold','FontSize',14);
h = [];
for t = 1:4, h(end+1) = scatter(NaN,NaN,80,ct(t,:),'o','filled','MarkerEdgeColor','k'); end
for m = 1:3, h(end+1) = scatter(NaN,NaN,80,[0.5 0.5 0.5],mk{m},'filled','MarkerEdgeColor','k'); end
legend(h,[target_names,model_names],'Location','northwest'); hold off; set(gca,'Box','off');
exportgraphics(f5,'Fig5_Diagnostic_Matrix.png','Resolution',300);
fprintf('   ✓ Fig5_Diagnostic_Matrix.png\n');

% Fig 6: Bootstrap Alpha
f6 = figure('Position',[100 100 1100 300],'Color','w');
for t = 1:4
    subplot(1,4,t);
    histogram(alpha_boot(:,t),'FaceColor',ct(t,:),'EdgeColor','k','FaceAlpha',0.7);
    hold on; xline(mean(alpha_boot(:,t),'omitnan'),'r--','LineWidth',2); hold off;
    xlabel('\alpha'); ylabel('Count');
    title(sprintf('%s: \\alpha=%.2f±%.2f',target_names{t},mean(alpha_boot(:,t),'omitnan'),std(alpha_boot(:,t),'omitnan')),'FontWeight','bold');
    set(gca,'Box','off');
end
sgtitle('Fig 6: Bootstrap Stability of ElasticNet \alpha','FontWeight','bold');
exportgraphics(f6,'Fig6_Bootstrap.png','Resolution',300);
fprintf('   ✓ Fig6_Bootstrap.png\n');

% Fig 7: Residual Analysis (ElasticNet)
f7 = figure('Position',[100 100 1100 600],'Color','w');
for t = 1:4
    S = ALL.(target_names{t}).ElasticNet;
    subplot(2,4,t);
    histogram(S.resid_test,20,'FaceColor',ct(t,:),'EdgeColor','k','FaceAlpha',0.7);
    hold on; xline(0,'r--','LineWidth',1.5); hold off;
    xlabel('Residual'); ylabel('Count');
    title(sprintf('%s (Bias=%.3f)',target_names{t},S.met_test.Bias),'FontWeight','bold'); set(gca,'Box','off');
    subplot(2,4,4+t);
    scatter(S.pred_test,S.resid_test,25,ct(t,:),'filled','MarkerFaceAlpha',0.5);
    hold on; yline(0,'k--'); hold off; xlabel('Predicted'); ylabel('Residual'); set(gca,'Box','off');
end
sgtitle('Fig 7: Residual Analysis (ElasticNet — Test)','FontWeight','bold');
exportgraphics(f7,'Fig7_Residuals.png','Resolution',300);
fprintf('   ✓ Fig7_Residuals.png\n');

% Fig 8: Sparsity Pattern
f8 = figure('Position',[100 100 1200 400],'Color','w');
for t = 1:4
    subplot(1,4,t);
    cR = abs(ALL.(target_names{t}).Ridge.coefs); cR = cR/max(cR+1e-15);
    cL = abs(ALL.(target_names{t}).Lasso.coefs); cL = cL/max(cL+1e-15);
    cE = abs(ALL.(target_names{t}).ElasticNet.coefs); cE = cE/max(cE+1e-15);
    barh(1:nFeat, [cR cL cE], 0.85);
    set(gca,'YTick',1:nFeat,'YTickLabel',feature_names,'FontSize',6);
    xlabel('Normalized |Coeff|'); title(target_names{t},'FontWeight','bold');
    if t==1, legend({'Ridge','Lasso','ElasticNet'},'FontSize',7,'Location','best'); end
    hold on; yline(3.5,'k-','LineWidth',2); yline(7.5,'k-','LineWidth',2); hold off; set(gca,'Box','off');
end
sgtitle('Fig 8: Feature Importance / Sparsity','FontWeight','bold');
exportgraphics(f8,'Fig8_Sparsity.png','Resolution',300);
fprintf('   ✓ Fig8_Sparsity.png\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 14: SAVE WORKSPACE
%  ════════════════════════════════════════════════════════════════════════

save('WhiteBox_Results.mat', 'ALL', 'alpha_boot', ...
     'X_train', 'X_test', 'Y_train', 'Y_test', ...
     'X_train_raw', 'X_test_raw', 'mu_train', 'sigma_train', ...
     'Raw_train', 'Raw_test', 'target_names', 'feature_names', ...
     'idx_geo', 'idx_age', 'idx_inj');

fprintf('\n   ✓ WhiteBox_Results.mat saved\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 15: FINAL SUMMARY
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  ★ COMPLETE                                                   ║\n');
fprintf('╠════════════════════════════════════════════════════════════════╣\n');
fprintf('║  Data:  %3d train / %3d test / %2d features / 4 targets      ║\n', nTrain, nTest, nFeat);
fprintf('║  Models: 3 × 4 = 12 fits + %d bootstrap resamples           ║\n', nBoot);
fprintf('╠════════════════════════════════════════════════════════════════╣\n');
fprintf('║  FILES: 6 CSV tables + 8 PNG figures + equations + workspace ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

fprintf('  BEST MODEL SUMMARY (ElasticNet):\n');
for t = 1:4
    S = ALL.(target_names{t}).ElasticNet;
    fprintf('    %s: α=%.2f λ=%.6f  R²=%.4f  d=%.4f  MAPE=%.1f%%  → %s\n', ...
        target_names{t}, S.alpha, S.lambda, S.met_test.R2, S.met_test.d, S.met_test.MAPE, S.diagnosis);
end
fprintf('\n');

%% ════════════════════════════════════════════════════════════════════════
%  LOCAL FUNCTIONS (must be at end of script)
%  ════════════════════════════════════════════════════════════════════════

function M = calc_metrics(y, yhat, p)
% All error metrics for model evaluation
    n = numel(y);
    ym = mean(y);
    e = y - yhat;
    SSres = sum(e.^2);
    SStot = sum((y - ym).^2);
    
    M.R2    = 1 - SSres / max(SStot, 1e-12);
    M.AdjR2 = 1 - (1 - M.R2)*(n-1) / max(n-p-1, 1);
    M.RMSE  = sqrt(mean(e.^2));
    M.MAE   = mean(abs(e));
    
    ok = abs(y) > 1e-8;
    if sum(ok) > 0, M.MAPE = 100*mean(abs(e(ok)./y(ok)));
    else, M.MAPE = NaN; end
    
    denom = sum((abs(yhat-ym) + abs(y-ym)).^2);
    if denom > 0, M.d = 1 - SSres/denom; else, M.d = NaN; end
    
    M.NSE = 1 - SSres / max(SStot, 1e-12);
    
    if std(y)>0 && std(yhat)>0, rc = corrcoef(y,yhat); M.r = rc(1,2);
    else, M.r = NaN; end
    
    a = std(yhat)/max(std(y),1e-12);
    b = mean(yhat)/max(abs(ym),1e-12);
    if ~isnan(M.r), M.KGE = 1-sqrt((M.r-1)^2+(a-1)^2+(b-1)^2);
    else, M.KGE = NaN; end
    
    M.Bias  = mean(yhat - y);
    M.SI    = M.RMSE / max(abs(ym), 1e-12);
    M.NRMSE = M.RMSE / max(max(y)-min(y), 1e-12);
end


function c = redblue_cmap(n)
% Blue → White → Red diverging colormap
    if nargin < 1, n = 256; end
    h = floor(n/2);
    c = [linspace(0,1,h)', linspace(0.2,1,h)', linspace(0.7,1,h)';
         linspace(1,0.7,n-h)', linspace(1,0.1,n-h)', linspace(1,0.1,n-h)'];
end
