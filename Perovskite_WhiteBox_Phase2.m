%% ========================================================================
%  PEROVSKITE WHITE-BOX MODELS — PHASE 2: EXTENDED REGRESSION SUITE
%  ========================================================================
%
%  PHASE 1 (done):  Ridge, Lasso, ElasticNet          → 3 models
%  PHASE 2 (this):  OLS, Stepwise, Polynomial,        → 7 models
%                   Logarithmic, Exponential,          ───────────
%                   Power Law, Physics-Composite       Total: 10
%
%  All 10 models produce EXPLICIT EQUATIONS.
%  All use same train/test split. All metrics comparable.
%
%  REQUIRES: WhiteBox_Results.mat from Phase 1 in current directory.
%  RUNTIME:  ~5–10 minutes (Polynomial takes longest)
%
%  AUTHOR:   JK — IISc Bengaluru / CPRI ERED
%  FOR:      Nature Energy Publication
%  ========================================================================

clc; close all;
rng(42, 'twister');

fprintf('╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  PEROVSKITE WHITE-BOX — PHASE 2: EXTENDED MODELS            ║\n');
fprintf('║  OLS | Stepwise | Polynomial | Log | Exp | Power | Physics  ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 1: LOAD PHASE 1 RESULTS
%  ════════════════════════════════════════════════════════════════════════

fprintf('── Loading Phase 1 workspace ─────────────────────────────────\n');

if ~isfile('WhiteBox_Results.mat')
    error('WhiteBox_Results.mat not found! Run Phase 1 first.');
end

load('WhiteBox_Results.mat');

nTrain = size(X_train, 1);
nTest  = size(X_test, 1);
nFeat  = size(X_train, 2);

fprintf('   ✓ Loaded: %d train, %d test, %d features, 4 targets\n', nTrain, nTest, nFeat);
fprintf('   ✓ Phase 1 models: Ridge, Lasso, ElasticNet\n\n');

% Model registry (Phase 1 + Phase 2)
all_model_names = {'Ridge','Lasso','ElasticNet', ...
    'OLS','Stepwise','Polynomial','Logarithmic','Exponential','PowerLaw','Physics6'};
nModels = 10;

% Colors for 10 models (consistent throughout all figures)
colors10 = [0.00 0.47 0.71;   % 1 Ridge        — blue
            0.90 0.22 0.28;   % 2 Lasso        — red
            0.17 0.62 0.56;   % 3 ElasticNet   — teal
            0.58 0.40 0.74;   % 4 OLS          — purple
            0.30 0.68 0.29;   % 5 Stepwise     — green
            0.96 0.64 0.38;   % 6 Polynomial   — orange
            0.55 0.34 0.29;   % 7 Logarithmic  — brown
            0.89 0.47 0.76;   % 8 Exponential  — pink
            0.50 0.50 0.50;   % 9 PowerLaw     — gray
            0.10 0.10 0.10];  % 10 Physics6    — black

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 2: MODEL 4 — OLS (MULTIPLE LINEAR REGRESSION)
%  ════════════════════════════════════════════════════════════════════════
%
%  y = b0 + Σ bi·xi   (no regularization, gives p-values)
%
%  This is the BASELINE. If Ridge/Lasso/ElasticNet don't beat OLS,
%  regularization isn't helping.
%  ════════════════════════════════════════════════════════════════════════

fprintf('╔═══ MODEL 4: OLS (Multiple Linear Regression) ═══════════════╗\n');

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    mdl = fitlm(X_train, y_tr);
    
    coefs     = mdl.Coefficients.Estimate(2:end);   % skip intercept
    intercept = mdl.Coefficients.Estimate(1);
    pvalues   = mdl.Coefficients.pValue(2:end);
    
    y_hat_tr = X_train * coefs + intercept;
    y_hat_te = X_test  * coefs + intercept;
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    % Kernel
    ac = abs(coefs);
    k_geo = sum(ac(idx_geo)); k_age = sum(ac(idx_age)); k_inj = sum(ac(idx_inj));
    ratio = k_age / max(k_geo, 1e-10);
    if ratio > 1, diag_str = 'Stability Limited'; else, diag_str = 'Scalability Limited'; end
    
    S = struct('coefs',coefs,'intercept',intercept,'pvalues',pvalues, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',k_geo,'k_age',k_age,'k_inj',k_inj,'ratio',ratio,'diagnosis',diag_str, ...
        'n_signif',sum(pvalues<0.05),'R2_adj',mdl.Rsquared.Adjusted, ...
        'F_stat',mdl.ModelFitVsNullModel.Fstat,'F_pval',mdl.ModelFitVsNullModel.Pvalue);
    
    ALL.(target_names{t}).OLS = S;
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%  F=%.1f (p=%.1e)  Sig features: %d/15  → %s\n', ...
        target_names{t}, met_te.R2, met_te.d, met_te.MAPE, S.F_stat, S.F_pval, S.n_signif, diag_str);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 3: MODEL 5 — STEPWISE REGRESSION (AIC-BASED SELECTION)
%  ════════════════════════════════════════════════════════════════════════
%
%  Forward-backward stepwise: adds/removes features to minimize AIC.
%  Produces PARSIMONIOUS model with only significant features.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 5: STEPWISE (AIC Selection) ════════════════════════╗\n');

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    [b, se, pval, inmodel, stats] = stepwisefit(X_train, y_tr, ...
        'PEnter', 0.05, 'PRemove', 0.10, 'Display', 'off');
    
    coefs     = b;                % 15×1 (zeros for excluded features)
    intercept = stats.intercept;
    
    y_hat_tr = X_train * coefs + intercept;
    y_hat_te = X_test  * coefs + intercept;
    
    met_tr = calc_metrics(y_tr, y_hat_tr, sum(inmodel));
    met_te = calc_metrics(y_te, y_hat_te, sum(inmodel));
    
    ac = abs(coefs);
    k_geo = sum(ac(idx_geo)); k_age = sum(ac(idx_age)); k_inj = sum(ac(idx_inj));
    ratio = k_age / max(k_geo, 1e-10);
    if ratio > 1, diag_str = 'Stability Limited'; else, diag_str = 'Scalability Limited'; end
    
    selected = feature_names(inmodel);
    
    S = struct('coefs',coefs,'intercept',intercept,'pvalues',pval, ...
        'inmodel',inmodel,'n_selected',sum(inmodel),'selected_names',{selected}, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',k_geo,'k_age',k_age,'k_inj',k_inj,'ratio',ratio,'diagnosis',diag_str);
    
    ALL.(target_names{t}).Stepwise = S;
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%  Selected: %d/15 → %s  │ %s\n', ...
        target_names{t}, met_te.R2, met_te.d, met_te.MAPE, sum(inmodel), ...
        strjoin(selected, ', '), diag_str);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 4: MODEL 6 — POLYNOMIAL REGRESSION (DEGREE 2, REGULARIZED)
%  ════════════════════════════════════════════════════════════════════════
%
%  y = b0 + Σbi·xi + Σbii·xi² + Σbij·xi·xj
%
%  15 linear + 15 squared + 105 interactions = 135 terms
%  Lasso (α=1) for maximum sparsity → interpretable polynomial equation.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 6: POLYNOMIAL DEGREE 2 (Lasso-regularized) ════════╗\n');
fprintf('  Building polynomial feature matrix...\n');

% Construct polynomial features
X_sq_tr = X_train.^2;
X_sq_te = X_test.^2;
sq_names = cellfun(@(s) [s, '_sq'], feature_names, 'Uni', false);

% All pairwise interactions
X_int_tr = []; X_int_te = []; int_names = {};
for i = 1:nFeat
    for j = (i+1):nFeat
        X_int_tr = [X_int_tr, X_train(:,i).*X_train(:,j)];
        X_int_te = [X_int_te, X_test(:,i).*X_test(:,j)];
        int_names{end+1} = [feature_names{i}, '_x_', feature_names{j}];
    end
end

X_poly_tr = [X_train, X_sq_tr, X_int_tr];
X_poly_te = [X_test,  X_sq_te, X_int_te];
poly_names = [feature_names, sq_names, int_names];
nPoly = size(X_poly_tr, 2);

fprintf('  Polynomial features: %d (15 linear + 15 squared + %d interactions)\n', nPoly, numel(int_names));

% Standardize polynomial features (training stats only)
mu_poly    = mean(X_poly_tr, 1);
sigma_poly = std(X_poly_tr, 0, 1);
sigma_poly(sigma_poly < 1e-10) = 1;
X_poly_tr_std = (X_poly_tr - mu_poly) ./ sigma_poly;
X_poly_te_std = (X_poly_te - mu_poly) ./ sigma_poly;

lambda_poly = logspace(-5, 2, 150);

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    [B, FI] = lasso(X_poly_tr_std, y_tr, 'Alpha', 1.0, ...
        'Lambda', lambda_poly, 'CV', 5, 'Standardize', false);
    
    coefs     = B(:, FI.IndexMinMSE);
    intercept = FI.Intercept(FI.IndexMinMSE);
    lambda_opt = FI.LambdaMinMSE;
    
    y_hat_tr = X_poly_tr_std * coefs + intercept;
    y_hat_te = X_poly_te_std * coefs + intercept;
    
    n_active = sum(abs(coefs) > 1e-10);
    met_tr = calc_metrics(y_tr, y_hat_tr, n_active);
    met_te = calc_metrics(y_te, y_hat_te, n_active);
    
    S = struct('coefs',coefs,'intercept',intercept,'lambda',lambda_opt, ...
        'n_active',n_active,'n_total',nPoly,'poly_names',{poly_names}, ...
        'mu_poly',mu_poly,'sigma_poly',sigma_poly, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN,'diagnosis','N/A (Polynomial)');
    
    ALL.(target_names{t}).Polynomial = S;
    % ── PATCH 4A: store top_terms and active_count for V5 publication script ──
      active_idx_p4 = find(abs(coefs) > 1e-10);
      [~, si_p4]    = sort(abs(coefs(active_idx_p4)), 'descend');
      top_n_p4      = min(5, numel(active_idx_p4));
      ALL.(target_names{t}).Polynomial.top_terms    = poly_names(active_idx_p4(si_p4(1:top_n_p4)));
      ALL.(target_names{t}).Polynomial.active_count = numel(active_idx_p4);
    % ── END PATCH 4A ─────────────────────────────────────────────────

fprintf('  [Patch 4A] Perovskite_WhiteBox_Phase2.m: add top_terms and\n');
fprintf('             active_count storage after ALL.Polynomial assignment.\n');
fprintf('             See code comments above for exact insertion point.\n\n');

    % Print top active terms
    active_idx = find(abs(coefs) > 1e-10);
    [~, sort_idx] = sort(abs(coefs(active_idx)), 'descend');
    top_n = min(5, numel(active_idx));
    top_terms = poly_names(active_idx(sort_idx(1:top_n)));
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%  λ=%.5f  Active: %d/%d  Top: %s\n', ...
        target_names{t}, met_te.R2, met_te.d, met_te.MAPE, lambda_opt, n_active, nPoly, ...
        strjoin(top_terms, ', '));
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 5: MODEL 7 — LOGARITHMIC REGRESSION
%  ════════════════════════════════════════════════════════════════════════
%
%  y = b0 + b1·ln(Day) + b2·ln(I) + b3·ln(V) + b4·ln(SA)
%       + b5·ln(Day)·ln(SA) + b6·ln(V)·ln(I) + ...
%
%  Uses 4 RAW inputs (Day, I, V, SA) in log-transformed space.
%  Natural for Voc which follows Shockley: Voc ∝ ln(photocurrent).
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 7: LOGARITHMIC REGRESSION ════════════════════════╗\n');

% Log-transform raw inputs
eps_log = 0.01;
Ltr = log(max(Raw_train, eps_log));   % n×4: ln(Day), ln(I), ln(V), ln(SA)
Lte = log(max(Raw_test, eps_log));

log_base = {'ln_Day','ln_I','ln_V','ln_SA'};

% Build enriched log features: 4 log + 6 interactions + 4 squared = 14
Ltr_full = [Ltr, Ltr.^2];
Lte_full = [Lte, Lte.^2];
log_names = [log_base, cellfun(@(s) [s, '_sq'], log_base, 'Uni', false)];

for i = 1:4
    for j = (i+1):4
        Ltr_full = [Ltr_full, Ltr(:,i).*Ltr(:,j)];
        Lte_full = [Lte_full, Lte(:,i).*Lte(:,j)];
        log_names{end+1} = [log_base{i}, '_x_', log_base{j}];
    end
end
nLog = size(Ltr_full, 2);

% Standardize
mu_log    = mean(Ltr_full, 1);
sigma_log = std(Ltr_full, 0, 1);
sigma_log(sigma_log < 1e-10) = 1;
Ltr_std = (Ltr_full - mu_log) ./ sigma_log;
Lte_std = (Lte_full - mu_log) ./ sigma_log;

fprintf('  Features: %d (4 log + 4 squared + 6 interactions)\n', nLog);

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    mdl = fitlm(Ltr_std, y_tr);
    coefs     = mdl.Coefficients.Estimate(2:end);
    intercept = mdl.Coefficients.Estimate(1);
    
    y_hat_tr = Ltr_std * coefs + intercept;
    y_hat_te = Lte_std * coefs + intercept;
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nLog);
    met_te = calc_metrics(y_te, y_hat_te, nLog);
    
    S = struct('coefs',coefs,'intercept',intercept, ...
        'log_names',{log_names},'mu_log',mu_log,'sigma_log',sigma_log, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN,'diagnosis','N/A (Log model)');
    
    ALL.(target_names{t}).Logarithmic = S;
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%\n', ...
        target_names{t}, met_te.R2, met_te.d, met_te.MAPE);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 6: MODEL 8 — EXPONENTIAL REGRESSION
%  ════════════════════════════════════════════════════════════════════════
%
%  ln(y) = b0 + Σ bi·xi   →   y = exp(b0 + Σ bi·xi)
%
%  Uses 15 STANDARDIZED physics features (same as Ridge/Lasso/EN).
%  Natural for degradation: performance decays exponentially.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 8: EXPONENTIAL REGRESSION ═════════════════════════╗\n');

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    % Log-transform targets (all positive, safe)
    y_tr_log = log(max(y_tr, 1e-6));
    
    mdl = fitlm(X_train, y_tr_log);
    coefs     = mdl.Coefficients.Estimate(2:end);
    intercept = mdl.Coefficients.Estimate(1);
    
    % Back-transform predictions: y = exp(ln_y_hat)
    y_hat_tr_log = X_train * coefs + intercept;
    y_hat_te_log = X_test  * coefs + intercept;
    y_hat_tr = exp(y_hat_tr_log);
    y_hat_te = exp(y_hat_te_log);
    
    % Metrics on ORIGINAL scale (not log)
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    % Kernel analysis (uses same 15 features)
    ac = abs(coefs);
    k_geo = sum(ac(idx_geo)); k_age = sum(ac(idx_age)); k_inj = sum(ac(idx_inj));
    ratio = k_age / max(k_geo, 1e-10);
    if ratio > 1, diag_str = 'Stability Limited'; else, diag_str = 'Scalability Limited'; end
    
    % Also compute R² in log-space
    y_te_log = log(max(y_te, 1e-6));
    R2_log = 1 - sum((y_te_log - y_hat_te_log).^2) / sum((y_te_log - mean(y_te_log)).^2);
    
    S = struct('coefs',coefs,'intercept',intercept,'R2_logspace',R2_log, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',k_geo,'k_age',k_age,'k_inj',k_inj,'ratio',ratio,'diagnosis',diag_str);
    
    ALL.(target_names{t}).Exponential = S;
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%  R²(log-space)=%.4f  → %s\n', ...
        target_names{t}, met_te.R2, met_te.d, met_te.MAPE, R2_log, diag_str);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 7: MODEL 9 — POWER LAW REGRESSION
%  ════════════════════════════════════════════════════════════════════════
%
%  y = C · Day^a1 · I^a2 · V^a3 · SA^a4
%
%  Linearized: ln(y) = ln(C) + a1·ln(Day) + a2·ln(I) + a3·ln(V) + a4·ln(SA)
%  Plus quadratic and interaction terms in log-space.
%
%  Common in materials science for scaling laws.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 9: POWER LAW REGRESSION ══════════════════════════╗\n');

% Use same log-transformed raw inputs as Logarithmic model
% BUT now also log-transform the targets

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    y_tr_log = log(max(y_tr, 1e-6));
    
    % Fit: ln(y) = b0 + Σbi·ln(raw_i) + interactions
    mdl = fitlm(Ltr_std, y_tr_log);
    coefs     = mdl.Coefficients.Estimate(2:end);
    intercept = mdl.Coefficients.Estimate(1);
    
    y_hat_tr_log = Ltr_std * coefs + intercept;
    y_hat_te_log = Lte_std * coefs + intercept;
    y_hat_tr = exp(y_hat_tr_log);
    y_hat_te = exp(y_hat_te_log);
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nLog);
    met_te = calc_metrics(y_te, y_hat_te, nLog);
    
    % R² in log-space
    y_te_log = log(max(y_te, 1e-6));
    R2_log = 1 - sum((y_te_log - y_hat_te_log).^2) / sum((y_te_log - mean(y_te_log)).^2);
    
    S = struct('coefs',coefs,'intercept',intercept,'R2_logspace',R2_log, ...
        'log_names',{log_names},'mu_log',mu_log,'sigma_log',sigma_log, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN,'diagnosis','N/A (Power Law)');
    
    ALL.(target_names{t}).PowerLaw = S;
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%  R²(log)=%.4f\n', ...
        target_names{t}, met_te.R2, met_te.d, met_te.MAPE, R2_log);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 8: MODEL 10 — PHYSICS-COMPOSITE (SHOCKLEY + DEGRADATION)
%  ════════════════════════════════════════════════════════════════════════
%
%  Uses 6 physics-selected features with DIRECT physical meaning:
%
%    Feature      Physics Basis
%    ──────────   ─────────────────────────────────
%    ln(SA)       Shockley diode / Rau reciprocity: Voc ∝ ln(EL)
%    exp(-Day/τ)  Burn-in degradation kinetics (τ=5 days)
%    SA·e^(-t/τ)  Degradation-weighted spectral quality
%    V_inj        Injection voltage level
%    P_inj        Electrical input power (V × I / max)
%    I_inj        Current injection level
%
%  This is the PHYSICIST'S MODEL: features chosen by physics, not statistics.
%  Parsimonious (6 parameters) yet physically complete.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 10: PHYSICS-COMPOSITE (6-parameter Shockley) ══════╗\n');

% Select 6 physics features by INDEX in the 15-feature space:
%   ln(SA) = feature 2,  exp_decay = feature 6,  SA_norm_exp = feature 7,
%   V_inj = feature 8,   P_inj = feature 14,     I_inj = feature 15
phys_idx = [2, 6, 7, 8, 14, 15];
phys_names = feature_names(phys_idx);
nPhys = numel(phys_idx);

% Kernel for these 6 features:
%   ln(SA)        → Geometry
%   exp_decay     → Aging
%   SA_norm_exp   → Aging
%   V_inj         → Injection
%   P_inj         → Injection
%   I_inj         → Injection
phys_kernel_geo = [1];         % ln(SA)
phys_kernel_age = [2, 3];     % exp_decay, SA_norm_exp
phys_kernel_inj = [4, 5, 6]; % V_inj, P_inj, I_inj

X_phys_tr = X_train(:, phys_idx);
X_phys_te = X_test(:, phys_idx);

fprintf('  Features: %s\n', strjoin(phys_names, ', '));

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    mdl = fitlm(X_phys_tr, y_tr);
    coefs     = mdl.Coefficients.Estimate(2:end);   % 6×1
    intercept = mdl.Coefficients.Estimate(1);
    pvalues   = mdl.Coefficients.pValue(2:end);
    
    y_hat_tr = X_phys_tr * coefs + intercept;
    y_hat_te = X_phys_te * coefs + intercept;
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nPhys);
    met_te = calc_metrics(y_te, y_hat_te, nPhys);
    
    ac = abs(coefs);
    k_geo = sum(ac(phys_kernel_geo));
    k_age = sum(ac(phys_kernel_age));
    k_inj = sum(ac(phys_kernel_inj));
    ratio = k_age / max(k_geo, 1e-10);
    if ratio > 1, diag_str = 'Stability Limited'; else, diag_str = 'Scalability Limited'; end
    
    % Map back to full 15-feature space for equation consistency
    coefs_full = zeros(nFeat, 1);
    coefs_full(phys_idx) = coefs;
    
    S = struct('coefs',coefs_full,'coefs_phys',coefs,'intercept',intercept, ...
        'pvalues',pvalues,'phys_idx',phys_idx,'phys_names',{phys_names}, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',k_geo,'k_age',k_age,'k_inj',k_inj,'ratio',ratio,'diagnosis',diag_str, ...
        'R2_adj',mdl.Rsquared.Adjusted);
    
    ALL.(target_names{t}).Physics6 = S;
    
    fprintf('  %s: R²=%.4f (AdjR²=%.4f)  d=%.4f  MAPE=%.1f%%  → %s (ratio=%.2f)\n', ...
        target_names{t}, met_te.R2, S.R2_adj, met_te.d, met_te.MAPE, diag_str, ratio);
    
    % Print individual p-values
    for f = 1:nPhys
        sig = '';
        if pvalues(f) < 0.001, sig = '***';
        elseif pvalues(f) < 0.01, sig = '**';
        elseif pvalues(f) < 0.05, sig = '*';
        end
        fprintf('         %-14s: β=%+.4f  p=%.4f %s\n', phys_names{f}, coefs(f), pvalues(f), sig);
    end
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 9: GRAND COMPARISON TABLE (all 10 models)
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║  GRAND COMPARISON — ALL 10 WHITE-BOX MODELS (TEST SET)                                                         ║\n');
fprintf('╠══════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('  %-5s %-13s %7s %7s %7s %7s %7s %7s %7s  %-16s\n', ...
    'Tgt','Model','R²','AdjR²','RMSE','MAE','MAPE%','d','KGE','Diagnosis');
fprintf('  %s\n', repmat('═', 1, 105));

% Build grand results matrix for export and figures
GRAND = struct();
for t = 1:4
    for m = 1:nModels
        mn = all_model_names{m};
        S = ALL.(target_names{t}).(mn);
        mt = S.met_test;
        
        % Compute AdjR2 consistently
        if isfield(S, 'R2_adj'), adjr2 = S.R2_adj;
        elseif isfield(mt, 'AdjR2'), adjr2 = mt.AdjR2;
        else, adjr2 = mt.R2; end
        
        diag = 'N/A';
        if isfield(S, 'diagnosis'), diag = S.diagnosis; end
        
        fprintf('  %-5s %-13s %7.4f %7.4f %7.4f %7.4f %7.1f %7.4f %7.4f  %-16s\n', ...
            target_names{t}, mn, mt.R2, adjr2, mt.RMSE, mt.MAE, mt.MAPE, mt.d, mt.KGE, diag);
        
        GRAND(t, m).R2   = mt.R2;
        GRAND(t, m).d    = mt.d;
        GRAND(t, m).MAPE = mt.MAPE;
        GRAND(t, m).KGE  = mt.KGE;
        GRAND(t, m).RMSE = mt.RMSE;
        GRAND(t, m).MAE  = mt.MAE;
    end
    fprintf('  %s\n', repmat('─', 1, 105));
end

% ─── Best model per target ───
fprintf('\n  ★ BEST MODEL PER TARGET (by R²):\n');
for t = 1:4
    r2_vals = arrayfun(@(m) GRAND(t,m).R2, 1:nModels);
    [best_r2, best_idx] = max(r2_vals);
    d_val = GRAND(t, best_idx).d;
    fprintf('    %s: %-13s → R²=%.4f  d=%.4f\n', target_names{t}, all_model_names{best_idx}, best_r2, d_val);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 10: EQUATIONS FOR ALL NEW MODELS
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ EQUATIONS (New Models) ═════════════════════════════════╗\n');

fid = fopen('Phase2_Equations.txt', 'w');

% OLS & Stepwise — same format as ElasticNet
for mn = {'OLS','Stepwise'}
    fprintf(fid, '\n═══ %s EQUATIONS (standardized features) ═══\n\n', upper(mn{1}));
    for t = 1:4
        S = ALL.(target_names{t}).(mn{1});
        eq = sprintf('%s = %.6f', target_names{t}, S.intercept);
        for f = 1:nFeat
            c = S.coefs(f);
            if abs(c) > 1e-10
                if c > 0, eq = [eq, sprintf(' + %.6f*%s', c, feature_names{f})];
                else,      eq = [eq, sprintf(' - %.6f*%s', abs(c), feature_names{f})];
                end
            end
        end
        fprintf(fid, '  %s\n\n', eq);
    end
end

% Exponential
fprintf(fid, '\n═══ EXPONENTIAL EQUATIONS ═══\n\n');
fprintf(fid, 'Form: y = exp(b0 + Σbi·xi)  where xi are standardized physics features\n\n');
for t = 1:4
    S = ALL.(target_names{t}).Exponential;
    eq = sprintf('%s = exp(%.6f', target_names{t}, S.intercept);
    for f = 1:nFeat
        c = S.coefs(f);
        if abs(c) > 1e-10
            if c > 0, eq = [eq, sprintf(' + %.6f*%s', c, feature_names{f})];
            else,      eq = [eq, sprintf(' - %.6f*%s', abs(c), feature_names{f})];
            end
        end
    end
    eq = [eq, ')'];
    fprintf(fid, '  %s\n\n', eq);
end

% Logarithmic
fprintf(fid, '\n═══ LOGARITHMIC EQUATIONS ═══\n\n');
fprintf(fid, 'Form: y = b0 + Σbi·f(ln(raw_inputs))  where raw = Day, I, V, SA\n\n');
for t = 1:4
    S = ALL.(target_names{t}).Logarithmic;
    eq = sprintf('%s = %.6f', target_names{t}, S.intercept);
    for f = 1:numel(S.log_names)
        c = S.coefs(f);
        if abs(c) > 1e-10
            if c > 0, eq = [eq, sprintf(' + %.6f*%s', c, S.log_names{f})];
            else,      eq = [eq, sprintf(' - %.6f*%s', abs(c), S.log_names{f})];
            end
        end
    end
    fprintf(fid, '  %s\n  (features standardized using Phase 2 log-space stats)\n\n', eq);
end

% Power Law
fprintf(fid, '\n═══ POWER LAW EQUATIONS ═══\n\n');
fprintf(fid, 'Form: y = C × Day^a1 × I^a2 × V^a3 × SA^a4 × ...\n');
fprintf(fid, '(fitted as: ln(y) = b0 + Σbi·f(ln(raw_inputs)))\n\n');
for t = 1:4
    S = ALL.(target_names{t}).PowerLaw;
    eq = sprintf('ln(%s) = %.6f', target_names{t}, S.intercept);
    for f = 1:numel(S.log_names)
        c = S.coefs(f);
        if abs(c) > 1e-10
            if c > 0, eq = [eq, sprintf(' + %.6f*%s', c, S.log_names{f})];
            else,      eq = [eq, sprintf(' - %.6f*%s', abs(c), S.log_names{f})];
            end
        end
    end
    fprintf(fid, '  %s\n\n', eq);
end

% Physics-Composite
fprintf(fid, '\n═══ PHYSICS-COMPOSITE (SHOCKLEY-6) EQUATIONS ═══\n\n');
fprintf(fid, 'Form: y = b0 + b1·ln(SA) + b2·exp(-Day/5) + b3·SA·exp(-Day/5)\n');
fprintf(fid, '             + b4·(V/6.2) + b5·(V·I/(6.2×150)) + b6·(I/150)\n');
fprintf(fid, 'Features are standardized. p-values indicate statistical significance.\n\n');
for t = 1:4
    S = ALL.(target_names{t}).Physics6;
    eq = sprintf('%s = %.6f', target_names{t}, S.intercept);
    for f = 1:numel(phys_idx)
        c = S.coefs_phys(f);
        sig = ''; if S.pvalues(f)<0.05, sig = '*'; end; if S.pvalues(f)<0.01, sig = '**'; end; if S.pvalues(f)<0.001, sig = '***'; end
        if c > 0, eq = [eq, sprintf(' + %.6f*%s%s', c, phys_names{f}, sig)];
        else,      eq = [eq, sprintf(' - %.6f*%s%s', abs(c), phys_names{f}, sig)];
        end
    end
    fprintf(fid, '  %s\n\n', eq);
end

% Polynomial (active terms only)
fprintf(fid, '\n═══ POLYNOMIAL EQUATIONS (active terms only) ═══\n\n');
for t = 1:4
    S = ALL.(target_names{t}).Polynomial;
    eq = sprintf('%s = %.6f', target_names{t}, S.intercept);
    active = find(abs(S.coefs) > 1e-10);
    [~, si] = sort(abs(S.coefs(active)), 'descend');
    for fi = 1:numel(active)
        f = active(si(fi));
        c = S.coefs(f);
        if c > 0, eq = [eq, sprintf('\n       + %.6f*%s', c, S.poly_names{f})];
        else,      eq = [eq, sprintf('\n       - %.6f*%s', abs(c), S.poly_names{f})];
        end
    end
    fprintf(fid, '  %s\n  (Active terms: %d/%d, standardized polynomial features)\n\n', eq, numel(active), S.n_total);
end

fclose(fid);
fprintf('\n  ✓ Phase2_Equations.txt saved\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 11: EXPORT CSV TABLES
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n── Exporting Phase 2 CSV files ──────────────────────────────\n');

% Grand Performance Table (all 10 models)
fid = fopen('Table_Grand_Performance.csv', 'w');
fprintf(fid, 'Target,Model,R2,Adj_R2,RMSE,MAE,MAPE,Willmott_d,NSE,KGE,Pearson_r,Bias,SI,NRMSE,Split\n');
for t = 1:4
    for m = 1:nModels
        S = ALL.(target_names{t}).(all_model_names{m});
        for sp = {'train','test'}
            if strcmp(sp{1},'train'), mt = S.met_train; else, mt = S.met_test; end
            fprintf(fid, '%s,%s,%.6f,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n', ...
                target_names{t}, all_model_names{m}, ...
                mt.R2, mt.AdjR2, mt.RMSE, mt.MAE, mt.MAPE, mt.d, mt.NSE, mt.KGE, mt.r, mt.Bias, mt.SI, mt.NRMSE, sp{1});
        end
    end
end
fclose(fid);
fprintf('   ✓ Table_Grand_Performance.csv (80 rows: 10 models × 4 targets × 2 splits)\n');

% Stepwise Selection Table
fid = fopen('Table_Stepwise_Selection.csv', 'w');
fprintf(fid, 'Target,N_Selected,Selected_Features,R2_Test,d_Test\n');
for t = 1:4
    S = ALL.(target_names{t}).Stepwise;
    fprintf(fid, '%s,%d,"%s",%.6f,%.6f\n', target_names{t}, S.n_selected, ...
        strjoin(S.selected_names, '; '), S.met_test.R2, S.met_test.d);
end
fclose(fid);
fprintf('   ✓ Table_Stepwise_Selection.csv\n');

% OLS p-values Table
fid = fopen('Table_OLS_pvalues.csv', 'w');
fprintf(fid, 'Feature,Kernel');
for t = 1:4, fprintf(fid, ',%s_coef,%s_pval,%s_sig', target_names{t}, target_names{t}, target_names{t}); end
fprintf(fid, '\n');
for f = 1:nFeat
    if ismember(f, idx_geo), kn = 'Geometry'; elseif ismember(f, idx_age), kn = 'Aging'; else, kn = 'Injection'; end
    fprintf(fid, '%s,%s', feature_names{f}, kn);
    for t = 1:4
        p = ALL.(target_names{t}).OLS.pvalues(f);
        c = ALL.(target_names{t}).OLS.coefs(f);
        if p < 0.001, sig = '***'; elseif p < 0.01, sig = '**'; elseif p < 0.05, sig = '*'; else, sig = ''; end
        fprintf(fid, ',%.8f,%.6f,%s', c, p, sig);
    end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_OLS_pvalues.csv\n');

% Polynomial active terms
fid = fopen('Table_Polynomial_Terms.csv', 'w');
fprintf(fid, 'Target,N_Active,N_Total,Lambda,R2_Test,Top_Terms\n');
for t = 1:4
    S = ALL.(target_names{t}).Polynomial;
    active = find(abs(S.coefs) > 1e-10);
    [~, si] = sort(abs(S.coefs(active)),'descend');
    top = S.poly_names(active(si(1:min(10,numel(active)))));
    fprintf(fid, '%s,%d,%d,%.6f,%.6f,"%s"\n', target_names{t}, S.n_active, S.n_total, S.lambda, S.met_test.R2, strjoin(top,'; '));
end
fclose(fid);
fprintf('   ✓ Table_Polynomial_Terms.csv\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 12: PUBLICATION FIGURES (Figs 9–16, same template)
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n── Generating Phase 2 figures ───────────────────────────────\n');

% ─── Fig 9: Grand R² Comparison (Heatmap) ───
f9 = figure('Position', [50 50 1100 500], 'Color', 'w');

R2_matrix = NaN(nModels, 4);
d_matrix  = NaN(nModels, 4);
MAPE_matrix = NaN(nModels, 4);
KGE_matrix = NaN(nModels, 4);
for t = 1:4, for m = 1:nModels
    R2_matrix(m,t) = GRAND(t,m).R2;
    d_matrix(m,t)  = GRAND(t,m).d;
    MAPE_matrix(m,t) = GRAND(t,m).MAPE;
    KGE_matrix(m,t)  = GRAND(t,m).KGE;
end; end

subplot(1,3,1);
imagesc(R2_matrix); colormap(gca, flipud(hot(256)));
caxis([0 max(R2_matrix(:))*1.05]); colorbar;
set(gca, 'YTick',1:nModels, 'YTickLabel',all_model_names, 'XTick',1:4, 'XTickLabel',target_names);
title('R^2 (higher=better)', 'FontWeight','bold');
% Add text labels
for m = 1:nModels, for t = 1:4
    text(t, m, sprintf('%.3f', R2_matrix(m,t)), 'HorizontalAlignment','center', 'FontSize',7, 'FontWeight','bold');
end; end

subplot(1,3,2);
imagesc(d_matrix); colormap(gca, flipud(hot(256)));
caxis([0 1]); colorbar;
set(gca, 'YTick',1:nModels, 'YTickLabel',all_model_names, 'XTick',1:4, 'XTickLabel',target_names);
title('Willmott d (higher=better)', 'FontWeight','bold');
for m = 1:nModels, for t = 1:4
    text(t, m, sprintf('%.3f', d_matrix(m,t)), 'HorizontalAlignment','center', 'FontSize',7, 'FontWeight','bold');
end; end

subplot(1,3,3);
imagesc(MAPE_matrix); colormap(gca, hot(256));  % reversed: high MAPE = hot
caxis([0 max(MAPE_matrix(:))]); colorbar;
set(gca, 'YTick',1:nModels, 'YTickLabel',all_model_names, 'XTick',1:4, 'XTickLabel',target_names);
title('MAPE % (lower=better)', 'FontWeight','bold');
for m = 1:nModels, for t = 1:4
    text(t, m, sprintf('%.1f', MAPE_matrix(m,t)), 'HorizontalAlignment','center', 'FontSize',7, 'FontWeight','bold');
end; end

sgtitle('Fig 9: Grand Model Comparison (10 White-Box Models × 4 Targets)', 'FontWeight','bold');
exportgraphics(f9, 'Fig9_Grand_Heatmap.png', 'Resolution', 300);
fprintf('   ✓ Fig9_Grand_Heatmap.png\n');

% ─── Fig 10: Grand R² Bar Chart ───
f10 = figure('Position', [50 50 1300 400], 'Color', 'w');
for t = 1:4
    subplot(1, 4, t);
    r2_vals = R2_matrix(:, t);
    b = barh(1:nModels, r2_vals, 0.7);
    b.FaceColor = 'flat';
    for m = 1:nModels, b.CData(m,:) = colors10(m,:); end
    set(gca, 'YTick', 1:nModels, 'YTickLabel', all_model_names, 'FontSize', 7, 'Box', 'off');
    xlabel('R^2', 'FontWeight', 'bold');
    title(sprintf('%s', target_names{t}), 'FontWeight', 'bold', 'FontSize', 12);
    xlim([min(0, min(r2_vals)-0.05), max(r2_vals)*1.15]);
    
    % Add value labels
    for m = 1:nModels
        text(r2_vals(m)+0.01, m, sprintf('%.3f', r2_vals(m)), 'FontSize', 7, 'VerticalAlignment', 'middle');
    end
end
sgtitle('Fig 10: R^2 Comparison — All Models', 'FontWeight', 'bold');
exportgraphics(f10, 'Fig10_Grand_R2_Bars.png', 'Resolution', 300);
fprintf('   ✓ Fig10_Grand_R2_Bars.png\n');

% ─── Fig 11: Measured vs Predicted for ALL new models (7×4 grid) ───
f11 = figure('Position', [30 30 1400 1400], 'Color', 'w');
new_model_names = all_model_names(4:10);
new_model_idx = 4:10;
for mi = 1:7
    mn = all_model_names{new_model_idx(mi)};
    for t = 1:4
        subplot(7, 4, (mi-1)*4+t);
        S = ALL.(target_names{t}).(mn);
        yt = Y_test(:,t); yp = S.pred_test;
        scatter(yt, yp, 15, colors10(new_model_idx(mi),:), 'filled', 'MarkerFaceAlpha', 0.5);
        hold on;
        lims = [min([yt;yp])*0.9, max([yt;yp])*1.1];
        plot(lims, lims, 'k--', 'LineWidth', 1);
        xlim(lims); ylim(lims); hold off;
        text(0.05, 0.95, sprintf('R²=%.3f\nd=%.3f', S.met_test.R2, S.met_test.d), ...
            'Units','normalized','VerticalAlignment','top','FontSize',6, 'BackgroundColor',[1 1 1 0.8]);
        if mi == 1, title(target_names{t}, 'FontWeight','bold'); end
        if t == 1, ylabel(mn, 'FontWeight','bold', 'FontSize', 8); end
        set(gca, 'FontSize', 6, 'Box', 'off');
    end
end
sgtitle('Fig 11: Measured vs Predicted — New Models (Test Set)', 'FontWeight', 'bold');
exportgraphics(f11, 'Fig11_New_MvP.png', 'Resolution', 300);
fprintf('   ✓ Fig11_New_MvP.png\n');

% ─── Fig 12: OLS Feature Significance (p-value heatmap) ───
f12 = figure('Position', [100 100 900 550], 'Color', 'w');
pval_matrix = NaN(nFeat, 4);
for t = 1:4
    pval_matrix(:,t) = ALL.(target_names{t}).OLS.pvalues;
end
imagesc(-log10(max(pval_matrix, 1e-20)));
colormap(gca, flipud(bone(256)));
cb = colorbar; cb.Label.String = '-log_{10}(p-value)';
hold on;
% Mark significance thresholds
for t = 1:4, for f = 1:nFeat
    p = pval_matrix(f,t);
    if p < 0.001, sig = '***'; clr = [0.8 0 0];
    elseif p < 0.01, sig = '**'; clr = [0.9 0.4 0];
    elseif p < 0.05, sig = '*'; clr = [0 0.5 0];
    else, sig = ''; clr = [0.5 0.5 0.5];
    end
    text(t, f, sig, 'HorizontalAlignment','center','FontSize',10,'Color',clr,'FontWeight','bold');
end; end
hold off;
set(gca, 'YTick',1:nFeat, 'YTickLabel',feature_names, 'XTick',1:4, 'XTickLabel',target_names, 'FontSize',8);
hold on; yline(3.5,'r-','LineWidth',2); yline(7.5,'r-','LineWidth',2); hold off;
text(4.7, 2, 'GEO', 'FontSize',9, 'FontWeight','bold', 'Color','r');
text(4.7, 5.5, 'AGE', 'FontSize',9, 'FontWeight','bold', 'Color','r');
text(4.7, 11, 'INJ', 'FontSize',9, 'FontWeight','bold', 'Color','r');
title('Fig 12: OLS Feature Significance (*p<0.05, **p<0.01, ***p<0.001)', 'FontWeight','bold');
exportgraphics(f12, 'Fig12_OLS_Significance.png', 'Resolution', 300);
fprintf('   ✓ Fig12_OLS_Significance.png\n');

% ─── Fig 13: Stepwise Feature Selection ───
f13 = figure('Position', [100 100 900 450], 'Color', 'w');
sel_matrix = zeros(nFeat, 4);
for t = 1:4
    sel_matrix(:,t) = ALL.(target_names{t}).Stepwise.inmodel;
end
imagesc(sel_matrix);
colormap(gca, [1 1 1; 0.17 0.62 0.56]);  % white=excluded, teal=selected
set(gca, 'YTick',1:nFeat, 'YTickLabel',feature_names, 'XTick',1:4, 'XTickLabel',target_names, 'FontSize',8);
hold on; yline(3.5,'r-','LineWidth',2); yline(7.5,'r-','LineWidth',2);
for t = 1:4, for f = 1:nFeat
    if sel_matrix(f,t)==1, text(t,f,'✓','HorizontalAlignment','center','FontSize',12,'FontWeight','bold'); end
end; end
hold off;
title('Fig 13: Stepwise Feature Selection (✓ = Selected by AIC)', 'FontWeight','bold');
exportgraphics(f13, 'Fig13_Stepwise_Selection.png', 'Resolution', 300);
fprintf('   ✓ Fig13_Stepwise_Selection.png\n');

% ─── Fig 14: Model Family Comparison (grouped by family) ───
f14 = figure('Position', [100 100 1200 350], 'Color', 'w');

% Group: Linear (Ridge/Lasso/EN/OLS/Step), NonLin (Poly/Exp), AltForm (Log/Power/Phys)
families = {'Linear','Linear','Linear','Linear','Linear','Polynomial','Log-Space','Exponential','Log-Space','Physics'};
family_colors = [0.00 0.47 0.71; 0.96 0.64 0.38; 0.89 0.47 0.76; 0.17 0.62 0.56; 0.50 0.50 0.50; 0.10 0.10 0.10];

for t = 1:4
    subplot(1,4,t);
    r2 = R2_matrix(:,t);
    d  = d_matrix(:,t);
    
    scatter(r2, d, 100, colors10, 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 1);
    hold on;
    for m = 1:nModels
        text(r2(m)+0.008, d(m), all_model_names{m}, 'FontSize', 5, 'Rotation', 0);
    end
    hold off;
    xlabel('R^2', 'FontWeight','bold'); ylabel('Willmott d', 'FontWeight','bold');
    title(target_names{t}, 'FontWeight','bold');
    set(gca, 'Box','off');
end
sgtitle('Fig 14: R^2 vs Willmott d — Model Comparison', 'FontWeight','bold');
exportgraphics(f14, 'Fig14_R2_vs_d.png', 'Resolution', 300);
fprintf('   ✓ Fig14_R2_vs_d.png\n');

% ─── Fig 15: Residual Comparison (best 4 models) ───
f15 = figure('Position', [100 100 1200 700], 'Color', 'w');

% Show residuals for: ElasticNet, Polynomial, Exponential, Physics6
show_models = {'ElasticNet','Polynomial','Exponential','Physics6'};
show_colors = colors10([3, 6, 8, 10], :);

for t = 1:4
    subplot(2,4,t);
    hold on;
    for mi = 1:4
        S = ALL.(target_names{t}).(show_models{mi});
        [f_hist, x_hist] = histcounts(S.met_test.Bias + S.pred_test - S.pred_test, 15);
        histogram(Y_test(:,t) - S.pred_test, 15, 'FaceColor', show_colors(mi,:), 'FaceAlpha', 0.3, 'EdgeColor','none');
    end
    xline(0, 'k--', 'LineWidth',1); hold off;
    xlabel('Residual'); ylabel('Count'); title(target_names{t}, 'FontWeight','bold');
    if t==1, legend(show_models, 'FontSize',6, 'Location','best'); end
    set(gca, 'Box','off', 'FontSize',7);
    
    subplot(2,4,4+t);
    hold on;
    for mi = 1:4
        S = ALL.(target_names{t}).(show_models{mi});
        scatter(S.pred_test, Y_test(:,t)-S.pred_test, 15, show_colors(mi,:), 'filled', 'MarkerFaceAlpha',0.4);
    end
    yline(0,'k--'); hold off;
    xlabel('Predicted'); ylabel('Residual');
    set(gca, 'Box','off', 'FontSize',7);
end
sgtitle('Fig 15: Residual Comparison — Key Models', 'FontWeight','bold');
exportgraphics(f15, 'Fig15_Residual_Comparison.png', 'Resolution', 300);
fprintf('   ✓ Fig15_Residual_Comparison.png\n');

% ─── Fig 16: Grand Kernel Diagnostic (models with kernel analysis) ───
f16 = figure('Position', [100 100 900 700], 'Color', 'w');
kernel_models = {'Ridge','Lasso','ElasticNet','OLS','Stepwise','Exponential','Physics6'};
kernel_model_idx = [1,2,3,4,5,8,10];
mk_shapes = {'o','s','d','^','v','p','h'};

ct = [0.00 0.47 0.71; 0.90 0.22 0.28; 0.17 0.62 0.56; 0.96 0.64 0.38];

hold on;
for mi = 1:numel(kernel_models)
    for t = 1:4
        S = ALL.(target_names{t}).(kernel_models{mi});
        if ~isnan(S.k_geo)
            scatter(S.k_geo, S.k_age, 100, ct(t,:), mk_shapes{mi}, 'filled', 'MarkerEdgeColor','k','LineWidth',1);
        end
    end
end

mx = 0;
for t = 1:4, for mi = 1:numel(kernel_models)
    S = ALL.(target_names{t}).(kernel_models{mi});
    if ~isnan(S.k_age), mx = max(mx, S.k_age); end
end; end
mx = mx * 1.15;
plot([0 mx],[0 mx],'k--','LineWidth',1.2);
fill([0 mx mx 0],[0 mx mx*2 mx*2],[0.9 0.2 0.3],'FaceAlpha',0.04,'EdgeColor','none');
text(0.2, mx*0.9, 'STABILITY LIMITED', 'FontSize',13, 'FontWeight','bold', 'Color',[0.8 0.15 0.2 0.4]);

xlabel('\alpha_{geo} (Geometry)', 'FontWeight','bold', 'FontSize',12);
ylabel('\alpha_{age} (Aging)', 'FontWeight','bold', 'FontSize',12);
title('Fig 16: Grand Diagnostic Matrix (7 models × 4 targets)', 'FontWeight','bold', 'FontSize',13);

h = [];
for t = 1:4, h(end+1) = scatter(NaN,NaN,80,ct(t,:),'o','filled','MarkerEdgeColor','k'); end
for mi = 1:numel(kernel_models), h(end+1) = scatter(NaN,NaN,80,[0.5 0.5 0.5],mk_shapes{mi},'filled','MarkerEdgeColor','k'); end
legend(h, [target_names, kernel_models], 'Location','northwest', 'FontSize',7);
hold off; set(gca, 'Box','off');
exportgraphics(f16, 'Fig16_Grand_Diagnostic.png', 'Resolution', 300);
fprintf('   ✓ Fig16_Grand_Diagnostic.png\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 13: SAVE COMBINED WORKSPACE
%  ════════════════════════════════════════════════════════════════════════

save('WhiteBox_Phase2_Results.mat', 'ALL', 'GRAND', 'all_model_names', ...
     'X_train', 'X_test', 'Y_train', 'Y_test', ...
     'X_train_raw', 'X_test_raw', 'mu_train', 'sigma_train', ...
     'Raw_train', 'Raw_test', 'target_names', 'feature_names', ...
     'idx_geo', 'idx_age', 'idx_inj', 'alpha_boot', ...
     'mu_poly', 'sigma_poly', 'poly_names', ...
     'mu_log', 'sigma_log', 'log_names', ...
     'phys_idx', 'phys_names', 'colors10', 'R2_matrix', 'd_matrix', 'MAPE_matrix');

fprintf('\n   ✓ WhiteBox_Phase2_Results.mat saved\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 14: FINAL SUMMARY
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  ★ PHASE 2 COMPLETE                                          ║\n');
fprintf('╠════════════════════════════════════════════════════════════════╣\n');
fprintf('║  NEW MODELS: OLS, Stepwise, Polynomial, Logarithmic,        ║\n');
fprintf('║              Exponential, Power Law, Physics-Composite       ║\n');
fprintf('║  TOTAL:      10 white-box models × 4 targets = 40 fits      ║\n');
fprintf('╠════════════════════════════════════════════════════════════════╣\n');
fprintf('║  FILES:                                                      ║\n');
fprintf('║    ✓ Phase2_Equations.txt                                    ║\n');
fprintf('║    ✓ Table_Grand_Performance.csv (all 10 models)             ║\n');
fprintf('║    ✓ Table_Stepwise_Selection.csv                            ║\n');
fprintf('║    ✓ Table_OLS_pvalues.csv                                   ║\n');
fprintf('║    ✓ Table_Polynomial_Terms.csv                              ║\n');
fprintf('║    ✓ Fig9–Fig16 .png (300 DPI)                               ║\n');
fprintf('║    ✓ WhiteBox_Phase2_Results.mat                             ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

fprintf('  ★ BEST MODEL PER TARGET (by R²):\n');
for t = 1:4
    r2_vals = R2_matrix(:, t);
    [best_r2, best_idx] = max(r2_vals);
    fprintf('    %s: %-13s → R²=%.4f  d=%.4f  MAPE=%.1f%%\n', ...
        target_names{t}, all_model_names{best_idx}, best_r2, ...
        d_matrix(best_idx,t), MAPE_matrix(best_idx,t));
end

fprintf('\n  MODEL RANKING (by average R² across all 4 targets):\n');
avg_r2 = mean(R2_matrix, 2);
[~, rank_idx] = sort(avg_r2, 'descend');
for r = 1:nModels
    m = rank_idx(r);
    fprintf('    %2d. %-13s  avg R²=%.4f  [Voc=%.3f Jsc=%.3f FF=%.3f Eff=%.3f]\n', ...
        r, all_model_names{m}, avg_r2(m), R2_matrix(m,1), R2_matrix(m,2), R2_matrix(m,3), R2_matrix(m,4));
end

fprintf('\n');

%% ════════════════════════════════════════════════════════════════════════
%  LOCAL FUNCTION
%  ════════════════════════════════════════════════════════════════════════

function M = calc_metrics(y, yhat, p)
    n = numel(y); ym = mean(y); e = y - yhat;
    SSres = sum(e.^2); SStot = sum((y-ym).^2);
    
    M.R2    = 1 - SSres / max(SStot, 1e-12);
    M.AdjR2 = 1 - (1-M.R2)*(n-1)/max(n-p-1,1);
    M.RMSE  = sqrt(mean(e.^2));
    M.MAE   = mean(abs(e));
    
    ok = abs(y) > 1e-8;
    if sum(ok)>0, M.MAPE = 100*mean(abs(e(ok)./y(ok))); else, M.MAPE = NaN; end
    
    denom = sum((abs(yhat-ym)+abs(y-ym)).^2);
    if denom>0, M.d = 1-SSres/denom; else, M.d = NaN; end
    
    M.NSE = 1 - SSres/max(SStot,1e-12);
    
    if std(y)>0 && std(yhat)>0, rc=corrcoef(y,yhat); M.r=rc(1,2); else, M.r=NaN; end
    
    a=std(yhat)/max(std(y),1e-12); b=mean(yhat)/max(abs(ym),1e-12);
    if ~isnan(M.r), M.KGE=1-sqrt((M.r-1)^2+(a-1)^2+(b-1)^2); else, M.KGE=NaN; end
    
    M.Bias  = mean(yhat-y);
    M.SI    = M.RMSE/max(abs(ym),1e-12);
    M.NRMSE = M.RMSE/max(max(y)-min(y),1e-12);
end
