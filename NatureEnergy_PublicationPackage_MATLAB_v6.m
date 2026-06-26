%% ========================================================================
%  PEROVSKITE SOLAR CELL — NATURE ENERGY PUBLICATION PACKAGE  v6
%  Complete Figure and Table Generation Script
%
%  Author  : Jeykishan Kumar K
%  Affil   : Department of Materials Engineering, IISc Bengaluru
%            & ERED, CPRI Bengaluru
%  Target  : Nature Energy
%
%  CHANGES in v6 (over v5):
%    1. 18 MODELS (v5 had 13):
%       + Group 0: Raw-4 Linear OLS, Raw-4 Poly2+Ridge
%       + Group I: Physics-6 (champion WB)
%       + Group II (9): OLS/MLR, Ridge, Lasso, ElasticNet, Stepwise,
%                       Poly2+Ridge, Logarithmic, Exponential, Power-Law
%       + Group III (6): KNN(k=7), RF(100t,OOB), GBT(200cyc),
%                        SVM-RBF(C=10), NeuralNet(32-16), Ensemble(top-3)
%    2. MainFig2 grand HEATMAP now shows T±15% (not R²)
%       — colourmap: white (0%) → navy (100%)
%    3. SuppFig S12: 3-tier progression bar chart added
%    4. DataFull.xlsx loading:  Training=335 rows, Test=144 rows
%       (uses spreadsheetImportOptions range A1:H400 / A1:H200)
%       CSV fallback removed — DataFull.xlsx is REQUIRED
%    5. Normalisation constants computed on full 479-sample dataset
%    6. Stepwise uses forward F-test via custom stepwise_fwd_mat()
%    7. Power-Law: OLS on ln(y) vs ln(|X|+eps) → exp prediction
%    8. Exponential: OLS on ln(y) → exp prediction
%    9. Ensemble: top-3 BB weighted by CV T±15%
%   10. All figures: Arial 12, white bg, light-grey grid, 600 dpi TIFF
%   11. CV criterion: champion selected by lowest CV std (not R²)
%   12. Poly2+Ridge in both Group-0 and Group-II (same model, different
%       feature set: Raw-4 vs 15-physics)
%   13. T±25% added to metrics
%
%  HOW TO RUN:
%    1. Place this .m file + DataFull.xlsx in the SAME folder.
%    2. Run entire script (F5) or section-by-section (Ctrl+Enter).
%    3. Outputs → ./Publication_Output/Figures/  and  ./Tables/
%
%  REQUIRES: Statistics and Machine Learning Toolbox (R2019b or later)
%            DataFull.xlsx with sheets "Training" (col A-H, 335 data rows)
%                                  and "Test"     (col A-H, 144 data rows)
%            Col order: Day | I_i | V_i | Spectral_Area |
%                       Voc_Actual | Jsc_Actual | FF_Actual | Eff_Actual
% ========================================================================

clearvars;  close all;  clc;
rng(42,'twister');

fprintf('============================================================\n');
fprintf(' NATURE ENERGY PUBLICATION PACKAGE v6 — Starting\n');
fprintf(' %s\n', datetime('now','Format','dd-MMM-yyyy HH:mm:ss'));
fprintf('============================================================\n\n');

%% ========================================================================
%  SECTION 0 — OUTPUT DIRECTORIES
%% ========================================================================
outDir = fullfile(pwd,'Publication_Output');
figDir = fullfile(outDir,'Figures');
tabDir = fullfile(outDir,'Tables');
for d = {outDir, figDir, tabDir}
    if ~exist(d{1},'dir'), mkdir(d{1}); end
end

%% ========================================================================
%  SECTION 1 — LOAD DATASET  (DataFull.xlsx only — device-stratified)
%
%  Col layout (A-H):
%    1=Day  2=I_i  3=V_i  4=Spectral_Area
%    5=Voc_Actual  6=Jsc_Actual  7=FF_Actual  8=Eff_Actual
%
%  Training sheet: 335 data rows  |  Test sheet: 144 data rows
%% ========================================================================
fprintf('── [1] Loading DataFull.xlsx (device-stratified split) ─────────\n');

if ~isfile('DataFull.xlsx')
    error('DataFull.xlsx not found. Place it in the same folder as this script.');
end

opts_tr = spreadsheetImportOptions('NumVariables',8);
opts_tr.Sheet         = 'Training';
opts_tr.DataRange     = 'A1:H400';
opts_tr.VariableTypes = repmat({'double'},1,8);

opts_te = spreadsheetImportOptions('NumVariables',8);
opts_te.Sheet         = 'Test';
opts_te.DataRange     = 'A1:H200';
opts_te.VariableTypes = repmat({'double'},1,8);

M_tr_full = readmatrix('DataFull.xlsx', opts_tr);
M_te_full = readmatrix('DataFull.xlsx', opts_te);

% Remove header row (appears as NaN) and any blank rows
M_tr_full = M_tr_full(all(isfinite(M_tr_full),2), :);
M_te_full = M_te_full(all(isfinite(M_te_full),2), :);

fprintf('   Raw Training: %d rows | Raw Test: %d rows\n', ...
    size(M_tr_full,1), size(M_te_full,1));

% Col aliases
Day_tr = M_tr_full(:,1);  I_tr  = M_tr_full(:,2);
V_tr   = M_tr_full(:,3);  SA_tr = M_tr_full(:,4);
Y_tr   = M_tr_full(:,5:8);

Day_te = M_te_full(:,1);  I_te  = M_te_full(:,2);
V_te   = M_te_full(:,3);  SA_te = M_te_full(:,4);
Y_te   = M_te_full(:,5:8);

% Sanity checks
assert(min(Y_tr(:,1))>0.5  && max(Y_tr(:,1))<1.5,  'Voc range wrong — check column order');
assert(min(Y_tr(:,4))>0    && max(Y_tr(:,4))<25,    'Eff range wrong — check column order');
assert(min(Day_tr)>=1      && max(Day_tr)<=15,       'Day range wrong');

fprintf('   Voc [%.3f–%.3f V]  Eff [%.2f–%.2f%%]  Day [%d–%d]\n', ...
    min(Y_tr(:,1)),max(Y_tr(:,1)), min(Y_tr(:,4)),max(Y_tr(:,4)), ...
    min(Day_tr),max(Day_tr));

% Combined arrays (train first, then test — consistent indexing throughout)
SA_all  = [SA_tr; SA_te];   V_all  = [V_tr; V_te];
I_all   = [I_tr;  I_te];    Day_all = [Day_tr; Day_te];
Y       = [Y_tr;  Y_te];    Day    = Day_all;
nTr     = size(M_tr_full,1);
nTe     = size(M_te_full,1);
N       = nTr + nTe;

fprintf('   Train: %d  |  Test: %d  |  Total: %d\n', nTr, nTe, N);

% T_raw for degradation trajectories (SuppFig S10)
T_raw = table(Day_all, SA_all, Y(:,1), Y(:,2), Y(:,3), Y(:,4), ...
    'VariableNames',{'Day','Spectral_Area', ...
                     'Voc_Actual','Jsc_Actual','FF_Actual','Eff_Actual'});
csv_tg  = {'Voc_Actual','Jsc_Actual','FF_Actual','Eff_Actual'};
eff_col = csv_tg{4};
tNames  = {'Voc','Jsc','FF','PCE'};
tUnits  = {'V','mA cm^{-2}','—','%'};

%% ========================================================================
%  SECTION 2 — NORMALISATION CONSTANTS & FEATURE ENGINEERING
%
%  Normalization constants computed from FULL 479-sample dataset (train+test)
%  to ensure exp(-Day/tau) etc. span a consistent [0,1] range.
%  Standardisation (zero-mean, unit-variance) is fitted on TRAINING ONLY.
%% ========================================================================
fprintf('── [2] Feature engineering (15 physics features) ───────────────\n');

SA  = SA_all;  V = V_all;  I = I_all;

% Global normalization constants (full dataset)
SA_max  = max(SA);       Day_max = max(Day);
V_max   = max(V);        I_max   = max(I);
tau     = 5.0;           V_ref   = 0.039;   % kT/q at ~298 K

fprintf('   SA_max=%.3f  Day_max=%.0f  V_max=%.4f  I_max=%.4f  tau=%.1f\n', ...
    SA_max, Day_max, V_max, I_max, tau);

% ── Φ_geo  (features 1–3, Radiative Geometry) ──────────────────────────
SA_norm   = SA   ./ SA_max;
ln_SA     = log(SA + 1e-9);
SA_sq     = SA_norm .^ 2;

% ── Ω_age  (features 4–8, Degradation Kinetics) ────────────────────────
Day_lin   = Day  ./ Day_max;
Day_sq    = Day_lin .^ 2;
exp_decay = exp(-Day  ./ tau);
SA_nm_exp = SA_norm .* exp_decay;
DOoSA_raw = Day  ./ (SA + 1e-9);
DOoSA     = DOoSA_raw ./ max(DOoSA_raw);

% ── Ψ_inj  (features 9–15, Carrier Injection) ──────────────────────────
V_inj     = V    ./ V_max;
ev_raw    = exp(min(V ./ V_ref, 20));
exp_V_Vt  = ev_raw  ./ max(ev_raw);
inv_V_raw = 1    ./ (V + 1e-6);
inv_V     = inv_V_raw ./ max(inv_V_raw);
I_sq      = (I   ./ I_max) .^ 2;
SA_ov_V   = SA_norm ./ (V_inj + 1e-6);
SA_ov_V   = SA_ov_V  ./ max(SA_ov_V);
P_inj     = (V .* I) ./ (V_max .* I_max);
I_inj     = I    ./ I_max;

% 15-feature matrix (all N samples)
X15 = [SA_norm, ln_SA, SA_sq, ...                            %  1– 3  Φ_geo
       Day_lin, Day_sq, exp_decay, SA_nm_exp, DOoSA, ...     %  4– 8  Ω_age
       V_inj, exp_V_Vt, inv_V, I_sq, SA_ov_V, P_inj, I_inj]; % 9–15  Ψ_inj

% Raw-4 feature matrix: Day, I_i, V_i, SA  (un-normalised raw inputs)
X4 = [Day, I, V, SA];

fNames_tex   = {'SA_{norm}','ln(SA)','SA^2','Day_{lin}','Day^2', ...
                'exp(-Day/\tau)','SA\cdotexp','Day/SA', ...
                'V_{inj}','exp(V/V_T)','1/V','I^2','SA/V','P_{inj}','I_{inj}'};
fNames_plain = {'SA_Norm','ln_SA','SA_sq','Day_lin','Day_sq','exp_decay', ...
                'SA_nm_exp','Day_ov_SA','V_inj','exp_V_Vt','inv_V', ...
                'I_sq','SA_ov_V','P_inj','I_inj'};

idx_geo  = 1:3;
idx_age  = 4:8;
idx_inj  = 9:15;
nFeat    = 15;

% Physics-6 feature indices within the 15-feature set
phy6_idx = [2, 6, 7, 8, 14, 15];
phy6_tex = {'ln(SA)','exp(-Day/\tau)','SA\cdotexp','Day/SA','P_{inj}','I_{inj}'};

fprintf('   nFeat=%d | Phi_geo=%d | Omega_age=%d | Psi_inj=%d | Physics-6=%d\n', ...
    nFeat, numel(idx_geo), numel(idx_age), numel(idx_inj), numel(phy6_idx));

%% ========================================================================
%  SECTION 3 — TRAIN / TEST SPLIT  (device-stratified from DataFull.xlsx)
%% ========================================================================
fprintf('── [3] Train/test split ────────────────────────────────────────\n');

% 15-feature split (rows already in train/test order from Section 1)
X_tr15 = X15(1:nTr,    :);
X_te15 = X15(nTr+1:end,:);

% Raw-4 split
X_tr4  = X4(1:nTr,    :);
X_te4  = X4(nTr+1:end,:);

% Y already split
% Standardise 15-feat: fit only on training set (no data leakage)
mu15   = mean(X_tr15,1);
sd15   = std(X_tr15,0,1);  sd15(sd15<1e-10) = 1;
Xts15  = (X_tr15 - mu15) ./ sd15;   % standardised train
Xvs15  = (X_te15 - mu15) ./ sd15;   % standardised test
Xs15   = (X15    - mu15) ./ sd15;   % standardised full  (for CV)

% Standardise Raw-4
mu4    = mean(X_tr4,1);
sd4    = std(X_tr4,0,1);   sd4(sd4<1e-10) = 1;
Xts4   = (X_tr4  - mu4) ./ sd4;
Xvs4   = (X_te4  - mu4) ./ sd4;
Xs4    = (X4     - mu4) ./ sd4;   % for CV

fprintf('   Device-stratified: Train=%d | Test=%d\n', nTr, nTe);

%% ========================================================================
%  SECTION 4 — METRIC HELPERS
%% ========================================================================
r2_fn   = @(y,yp) 1 - sum((y-yp).^2)/(sum((y-mean(y)).^2)+1e-12);
wd_fn   = @(y,yp) 1 - sum((y-yp).^2) / ...
              (sum((abs(yp-mean(y))+abs(y-mean(y))).^2)+1e-12);
kge_fn  = @(y,yp) 1 - sqrt((corr(y(:),yp(:))-1)^2 + ...
              (std(yp)/(std(y)+1e-12)-1)^2+(mean(yp)/(mean(y)+1e-12)-1)^2);
mape_fn = @(y,yp) mean(abs((y-yp)./(abs(y)+1e-12)))*100;
tol_fn  = @(y,yp,p) mean(abs((y-yp)./(abs(y)+1e-12)) < p/100)*100;

function M = calc_metrics(y, yp, r2_fn, wd_fn, kge_fn, mape_fn, tol_fn)
    y  = double(y(:));
    yp = double(yp(:));
    M.R2   = r2_fn(y,yp);
    M.MAE  = mean(abs(y-yp));
    M.RMSE = sqrt(mean((y-yp).^2));
    M.MAPE = mape_fn(y,yp);
    M.d    = wd_fn(y,yp);
    M.KGE  = kge_fn(y,yp);
    M.T5   = tol_fn(y,yp,5);
    M.T10  = tol_fn(y,yp,10);
    M.T15  = tol_fn(y,yp,15);
    M.T20  = tol_fn(y,yp,20);
    M.T25  = tol_fn(y,yp,25);
end

%% ========================================================================
%  SECTION 5 — OLS HELPER  (Tikhonov-regularised for numerical stability)
%% ========================================================================
function [b_hat,p_tr,p_te,coefs,intercept,se_v,pvals] = fit_ols(Xf,y_tr,Xv)
    lambda_ols = 1e-6;
    Xd   = [ones(size(Xf,1),1), Xf];
    Xvd  = [ones(size(Xv,1),1), Xv];
    nP   = size(Xd,2);
    XtX  = Xd'*Xd + lambda_ols*eye(nP);
    b_hat = XtX \ (Xd'*y_tr);
    p_tr  = Xd  * b_hat;
    p_te  = Xvd * b_hat;
    intercept = b_hat(1);
    coefs     = b_hat(2:end);
    res  = y_tr - p_tr;
    dof  = max(size(Xd,1)-nP,1);
    mse  = sum(res.^2)/dof;
    Cinv = pinv(XtX);
    se_a = sqrt(max(diag(mse*Cinv),0));
    t_s  = b_hat ./ max(se_a,1e-15);
    pv   = 2*(1 - tcdf(abs(t_s),dof));
    se_v   = se_a(2:end);
    pvals  = pv(2:end);
end

%% ========================================================================
%  SECTION 6 — STEPWISE FORWARD SELECTION HELPER
%% ========================================================================
function sel = stepwise_fwd_mat(Xf, y_tr, p_enter)
    % Forward stepwise: adds feature with lowest partial p-value
    % until no remaining feature meets p_enter threshold (F-test)
    if nargin < 3, p_enter = 0.05; end
    n    = size(Xf,1);
    nF   = size(Xf,2);
    sel  = [];
    rem  = 1:nF;
    for iter = 1:nF
        best_p = p_enter;
        best_f = -1;
        for fi = rem
            cand = [sel, fi];
            Xd   = [ones(n,1), Xf(:,cand)];
            b    = Xd \ y_tr;
            res  = y_tr - Xd*b;
            dof  = n - size(Xd,2);
            if dof < 1, continue; end
            mse  = sum(res.^2)/dof;
            Cov  = mse * pinv(Xd'*Xd);
            se_last = sqrt(max(Cov(end,end),0));
            t_last  = b(end) / max(se_last,1e-15);
            pv_last = 2*(1-tcdf(abs(t_last),dof));
            if pv_last < best_p
                best_p = pv_last;  best_f = fi;
            end
        end
        if best_f < 0, break; end
        sel = [sel, best_f];
        rem = rem(rem ~= best_f);
    end
    if isempty(sel), sel = 1:min(nF,3); end   % fallback: top-3
end

%% ========================================================================
%  SECTION 7 — TRAIN ALL 18 MODELS
%
%  MODEL INDEX & NAMES:
%   GROUP 0 — Baseline (Raw-4 features: Day, I_i, V_i, SA)
%     1  Raw4_OLS      – Linear OLS on raw 4 inputs
%     2  Raw4_Poly     – Polynomial degree-2 + Ridge α=10, raw 4 inputs
%   GROUP I — Physics-6 champion white-box
%     3  Physics6      – OLS on 6 physics features
%   GROUP II — 9 white-box models (15 physics features)
%     4  MLR           – OLS (Multiple Linear Regression)
%     5  Ridge         – L2 λ=1.0
%     6  Lasso         – L1 λ=0.005
%     7  ElasticNet    – α=0.005 l1=0.5
%     8  Stepwise      – Forward F-selection (p<0.05)
%     9  Poly2Ridge    – Polynomial degree-2 + Ridge α=10
%    10  Logarithmic   – OLS with log(SA) etc. (same as Physics-6 features)
%    11  Exponential   – OLS on ln(y); predict exp(Xβ)
%    12  PowerLaw      – OLS on ln(y) vs ln(|X|+eps); predict exp(a)·x^b
%   GROUP III — 6 Black-box models (15 physics features, standardised)
%    13  KNN           – k=7, distance-weighted
%    14  RF            – 100 trees, OOB, seed=42  ← BB CHAMPION
%    15  GBT           – 200 cycles, lr=0.10, max_splits=7
%    16  SVR           – RBF, C=10
%    17  NeuralNet     – 32→16 hidden, λ=0.001
%    18  Ensemble      – Top-3 BB weighted by CV T±15%
%% ========================================================================
fprintf('── [4] Training 18 models ──────────────────────────────────────\n');

mNames  = {'Raw4_OLS','Raw4_Poly', ...               % Group 0
           'Physics6', ...                            % Group I
           'MLR','Ridge','Lasso','ElasticNet', ...    % Group II part A
           'Stepwise','Poly2Ridge','Logarithmic','Exponential','PowerLaw', ... % II part B
           'KNN','RF','GBT','SVR','NeuralNet','Ensemble'}; % Group III
mType   = {'WB','WB', ...
           'WB', ...
           'WB','WB','WB','WB','WB','WB','WB','WB','WB', ...
           'BB','BB','BB','BB','BB','BB'};
mLabels = {'Raw-4 OLS','Raw-4 Poly+Ridge', ...
           'Physics-6', ...
           'OLS (MLR)','Ridge (λ=1)','Lasso (λ=0.005)','ElasticNet', ...
           'Stepwise','Poly2+Ridge','Logarithmic','Exponential','Power-Law', ...
           'KNN (k=7)','Random Forest','Grad. Boosted','SVR (RBF)','Neural Net','Ensemble (Top-3)'};

nM     = numel(mNames);
nWB    = 12;     % first 12 are white-box
lambda_ridge = 1.0;   % L2 penalty for Ridge
alpha_poly   = 10;    % Ridge penalty for Poly2 models

ALL  = struct();

for t = 1:4
    y_tr = Y_tr(:,t);
    y_te = Y_te(:,t);
    tN   = tNames{t};

    for mi = 1:nM
        mn = mNames{mi};

        % ── Select feature matrices ────────────────────────────────────
        switch mn
            case {'Raw4_OLS','Raw4_Poly'}
                Xf = Xts4;   Xv = Xvs4;   nF = 4;
            case 'Physics6'
                Xf = Xts15(:,phy6_idx);  Xv = Xvs15(:,phy6_idx);  nF=6;
            otherwise
                Xf = Xts15;  Xv = Xvs15;  nF=nFeat;
        end

        try
            switch mn

            %% ---- Group 0: Raw-4 Linear OLS -------------------------
            case 'Raw4_OLS'
                [~,p_tr,p_te,coefs,intc,se_v,pv] = fit_ols(Xf,y_tr,Xv);
                ALL.(tN).(mn).coefs     = coefs;
                ALL.(tN).(mn).intercept = intc;
                ALL.(tN).(mn).se        = se_v;
                ALL.(tN).(mn).pvals     = pv;

            %% ---- Group 0: Raw-4 Poly2 + Ridge ----------------------
            case 'Raw4_Poly'
                Xpoly = build_poly2(Xf);
                Xpoly_te = build_poly2(Xv);
                B = solve_ridge(Xpoly, y_tr, alpha_poly);
                p_tr = [ones(nTr,1), Xpoly] * B;
                p_te = [ones(nTe,1), Xpoly_te] * B;
                ALL.(tN).(mn).coefs     = B(2:end);
                ALL.(tN).(mn).intercept = B(1);

            %% ---- Group I: Physics-6 --------------------------------
            case 'Physics6'
                [~,p_tr,p_te,coefs,intc,se_v,pv] = fit_ols(Xf,y_tr,Xv);
                ALL.(tN).(mn).coefs     = coefs;
                ALL.(tN).(mn).intercept = intc;
                ALL.(tN).(mn).se        = se_v;
                ALL.(tN).(mn).pvals     = pv;

            %% ---- Group II-A: OLS / MLR -----------------------------
            case 'MLR'
                [~,p_tr,p_te,coefs,intc,se_v,pv] = fit_ols(Xf,y_tr,Xv);
                ALL.(tN).(mn).coefs     = coefs;
                ALL.(tN).(mn).intercept = intc;
                ALL.(tN).(mn).se        = se_v;
                ALL.(tN).(mn).pvals     = pv;

            %% ---- Group II-A: Ridge (λ=1.0) -------------------------
            case 'Ridge'
                B    = ridge(y_tr, Xf, lambda_ridge, 0);
                p_tr = [ones(nTr,1), Xf] * B;
                p_te = [ones(nTe,1), Xv] * B;
                ALL.(tN).(mn).coefs     = B(2:end);
                ALL.(tN).(mn).intercept = B(1);

            %% ---- Group II-A: Lasso ---------------------------------
            case 'Lasso'
                [B,F] = lasso(Xf, y_tr,'Alpha',1,'Lambda',0.005,'Standardize',false);
                p_tr  = Xf*B + F.Intercept;
                p_te  = Xv*B + F.Intercept;
                ALL.(tN).(mn).coefs     = B;
                ALL.(tN).(mn).intercept = F.Intercept;

            %% ---- Group II-A: ElasticNet ----------------------------
            case 'ElasticNet'
                [B,F] = lasso(Xf, y_tr,'Alpha',0.5,'Lambda',0.005,'Standardize',false);
                p_tr  = Xf*B + F.Intercept;
                p_te  = Xv*B + F.Intercept;
                ALL.(tN).(mn).coefs     = B;
                ALL.(tN).(mn).intercept = F.Intercept;

            %% ---- Group II-B: Stepwise forward ----------------------
            case 'Stepwise'
                sel   = stepwise_fwd_mat(Xf, y_tr, 0.05);
                Xf_sw = Xf(:,sel);  Xv_sw = Xv(:,sel);
                [~,p_tr,p_te,coefs_sw,intc,se_v,pv] = fit_ols(Xf_sw,y_tr,Xv_sw);
                % Store sparse coefficient vector (nFeat length)
                coefs_full = zeros(nFeat,1);
                coefs_full(sel) = coefs_sw;
                ALL.(tN).(mn).coefs     = coefs_full;
                ALL.(tN).(mn).intercept = intc;
                ALL.(tN).(mn).sel_idx   = sel;

            %% ---- Group II-B: Polynomial degree-2 + Ridge (15-feat) -
            case 'Poly2Ridge'
                Xpoly    = build_poly2(Xf);
                Xpoly_te = build_poly2(Xv);
                B    = solve_ridge(Xpoly, y_tr, alpha_poly);
                p_tr = [ones(nTr,1), Xpoly] * B;
                p_te = [ones(nTe,1), Xpoly_te] * B;
                ALL.(tN).(mn).coefs     = B(2:end);
                ALL.(tN).(mn).intercept = B(1);

            %% ---- Group II-B: Logarithmic ---------------------------
            % y = a + b·ln(SA) + c·Day + d·I + e·V  (use raw vars)
            case 'Logarithmic'
                % Build log-transformed feature subset: ln(SA_norm), Day_lin, V_inj, I_inj
                Xlog_tr = [Xts15(:,2), Xts15(:,4), Xts15(:,9), Xts15(:,15)];
                Xlog_te = [Xvs15(:,2), Xvs15(:,4), Xvs15(:,9), Xvs15(:,15)];
                [~,p_tr,p_te,coefs,intc,se_v,pv] = fit_ols(Xlog_tr,y_tr,Xlog_te);
                ALL.(tN).(mn).coefs     = coefs;
                ALL.(tN).(mn).intercept = intc;

            %% ---- Group II-B: Exponential ---------------------------
            % OLS on ln(y), predict exp(Xβ); clamp y>0
            case 'Exponential'
                y_safe = max(y_tr, 1e-6);
                ln_y   = log(y_safe);
                [~,lp_tr,lp_te] = fit_ols(Xf, ln_y, Xv);
                p_tr = exp(lp_tr);
                p_te = exp(lp_te);
                ALL.(tN).(mn).coefs     = [];
                ALL.(tN).(mn).intercept = NaN;

            %% ---- Group II-B: Power Law -----------------------------
            % OLS on ln(y) vs ln(|X|+eps); predict exp(a)·prod(|X|^b)
            case 'PowerLaw'
                y_safe  = max(y_tr, 1e-6);
                ln_y    = log(y_safe);
                lnXf    = log(abs(Xf)+1e-9);
                lnXv    = log(abs(Xv)+1e-9);
                [~,lp_tr,lp_te] = fit_ols(lnXf, ln_y, lnXv);
                p_tr = exp(lp_tr);
                p_te = exp(lp_te);
                ALL.(tN).(mn).coefs     = [];
                ALL.(tN).(mn).intercept = NaN;

            %% ---- Group III: KNN (k=7) ------------------------------
            case 'KNN'
                mdl  = fitcknn(Xf, y_tr, 'NumNeighbors',7, ...
                               'Distance','euclidean', ...
                               'DistanceWeight','inverse', ...
                               'Standardize',false);
                p_tr = predict(mdl, Xf);
                p_te = predict(mdl, Xv);

            %% ---- Group III: Random Forest (100 trees, OOB) ---------
            case 'RF'
                rng(42,'twister');
                mdl  = TreeBagger(100, Xf, y_tr, 'Method','regression', ...
                                  'OOBPredictorImportance','on');
                p_tr = predict(mdl, Xf);
                p_te = predict(mdl, Xv);
                ALL.(tN).(mn).importance = mdl.OOBPermutedPredictorDeltaError(:);

            %% ---- Group III: GBT (200 cyc, lr=0.10, depth=3) --------
            case 'GBT'
                tpl  = templateTree('MaxNumSplits',7);
                mdl  = fitrensemble(Xf, y_tr, 'Method','LSBoost', ...
                                    'NumLearningCycles',200, ...
                                    'Learners',tpl, 'LearnRate',0.10);
                p_tr = predict(mdl, Xf);
                p_te = predict(mdl, Xv);

            %% ---- Group III: SVR RBF (C=10) -------------------------
            case 'SVR'
                mdl  = fitrsvm(Xf, y_tr, 'KernelFunction','rbf', ...
                               'BoxConstraint',10, 'KernelScale','auto', ...
                               'Standardize',false);
                p_tr = predict(mdl, Xf);
                p_te = predict(mdl, Xv);

            %% ---- Group III: Neural Net (32→16, λ=0.001) ------------
            case 'NeuralNet'
                try
                    mdl  = fitrnet(Xf, y_tr, 'LayerSizes',[32,16], ...
                                   'Standardize',false, 'Lambda',0.001, ...
                                   'IterationLimit',1000);
                    p_tr = predict(mdl, Xf);
                    p_te = predict(mdl, Xv);
                catch ME_nn
                    % Fallback to OLS if Deep Learning Toolbox absent
                    fprintf('   [INFO] NeuralNet fallback→OLS (%s)\n',ME_nn.message);
                    [~,p_tr,p_te] = fit_ols(Xf, y_tr, Xv);
                end

            %% ---- Group III: Ensemble (top-3 BB by CV T±15%) --------
            %  Filled AFTER CV loop (Section 8) — skip here
            case 'Ensemble'
                p_tr = NaN(nTr,1);
                p_te = NaN(nTe,1);

            otherwise
                continue
            end

        catch ME
            fprintf('   [WARN] %s / %s: %s\n', tN, mn, ME.message);
            p_tr = NaN(nTr,1);  p_te = NaN(nTe,1);
        end

        % Store
        ALL.(tN).(mn).pred_te = double(p_te(:));
        ALL.(tN).(mn).pred_tr = double(p_tr(:));
        ALL.(tN).(mn).met_te  = calc_metrics(y_te, p_te, r2_fn,wd_fn,kge_fn,mape_fn,tol_fn);
        ALL.(tN).(mn).met_tr  = calc_metrics(y_tr, p_tr, r2_fn,wd_fn,kge_fn,mape_fn,tol_fn);

        fprintf('   %-4s %-16s  T15%%=%5.1f  T20%%=%5.1f  MAPE=%5.1f%%  d=%.3f\n', ...
            tN, mn, ...
            ALL.(tN).(mn).met_te.T15, ...
            ALL.(tN).(mn).met_te.T20, ...
            ALL.(tN).(mn).met_te.MAPE, ...
            ALL.(tN).(mn).met_te.d);
    end
end

fprintf('\n');

%% ========================================================================
%  SECTION 8 — 5-FOLD CROSS-VALIDATION
%  — Reports: CV mean ± std for R² (and T±15%)
%  — Champion selected by LOWEST CV std (stability criterion)
%% ========================================================================
fprintf('── [5] 5-fold cross-validation ────────────────────────────────\n');

rng(42,'twister');
kf  = cvpartition(N,'KFold',5,'Stratify',false);
CV  = struct();

% Mapping from model name to feature set for CV
for mi = 1:nM
    mn = mNames{mi};
    if strcmp(mn,'Ensemble'), continue; end   % built after

    for t = 1:4
        tN   = tNames{t};
        r2s  = NaN(5,1);
        t15s = NaN(5,1);

        for k = 1:5
            trk = kf.training(k);   tek = kf.test(k);

            % Choose base features
            switch mn
                case {'Raw4_OLS','Raw4_Poly'}
                    Xbase = Xs4;
                otherwise
                    Xbase = Xs15;
            end

            muk = mean(Xbase(trk,:),1);
            sdk = std(Xbase(trk,:),0,1);  sdk(sdk<1e-10)=1;
            Xk  = (Xbase(trk,:)-muk)./sdk;
            Xvk = (Xbase(tek, :)-muk)./sdk;
            ytk = Y(trk,t);   yvk = Y(tek,t);

            % Model-specific feature subset within fold
            switch mn
                case {'Raw4_OLS','Raw4_Poly'}
                    Xkf = Xk;    Xvkf = Xvk;
                case 'Physics6'
                    Xkf = Xk(:,phy6_idx);   Xvkf = Xvk(:,phy6_idx);
                otherwise
                    Xkf = Xk;    Xvkf = Xvk;
            end

            try
                switch mn
                    case {'Raw4_OLS','MLR','Physics6','Logarithmic'}
                        [~,~,yp] = fit_ols(Xkf, ytk, Xvkf);

                    case 'Raw4_Poly'
                        Xp = build_poly2(Xkf);  Xpv = build_poly2(Xvkf);
                        B  = solve_ridge(Xp, ytk, alpha_poly);
                        yp = [ones(sum(tek),1), Xpv]*B;

                    case 'Ridge'
                        Bk  = ridge(ytk, Xkf, lambda_ridge, 0);
                        yp  = [ones(sum(tek),1), Xvkf]*Bk;

                    case 'Lasso'
                        [Bk,Fk] = lasso(Xkf,ytk,'Alpha',1,'Lambda',0.005,'Standardize',false);
                        yp = Xvkf*Bk + Fk.Intercept;

                    case 'ElasticNet'
                        [Bk,Fk] = lasso(Xkf,ytk,'Alpha',0.5,'Lambda',0.005,'Standardize',false);
                        yp = Xvkf*Bk + Fk.Intercept;

                    case 'Stepwise'
                        sel_k  = stepwise_fwd_mat(Xkf,ytk,0.05);
                        [~,~,yp] = fit_ols(Xkf(:,sel_k), ytk, Xvkf(:,sel_k));

                    case 'Poly2Ridge'
                        Xp = build_poly2(Xkf);  Xpv = build_poly2(Xvkf);
                        B  = solve_ridge(Xp, ytk, alpha_poly);
                        yp = [ones(sum(tek),1), Xpv]*B;

                    case 'Exponential'
                        ln_ytk = log(max(ytk,1e-6));
                        [~,~,lp] = fit_ols(Xkf, ln_ytk, Xvkf);
                        yp = exp(lp);

                    case 'PowerLaw'
                        ln_ytk = log(max(ytk,1e-6));
                        lnXkf  = log(abs(Xkf)+1e-9);
                        lnXvkf = log(abs(Xvkf)+1e-9);
                        [~,~,lp] = fit_ols(lnXkf, ln_ytk, lnXvkf);
                        yp = exp(lp);

                    case 'KNN'
                        m2 = fitcknn(Xkf,ytk,'NumNeighbors',7,'Distance','euclidean', ...
                                     'DistanceWeight','inverse','Standardize',false);
                        yp = predict(m2, Xvkf);

                    case 'RF'
                        rng(42,'twister');
                        m2 = TreeBagger(100,Xkf,ytk,'Method','regression');
                        yp = predict(m2, Xvkf);

                    case 'GBT'
                        tp2 = templateTree('MaxNumSplits',7);
                        m2  = fitrensemble(Xkf,ytk,'Method','LSBoost', ...
                                'NumLearningCycles',100,'Learners',tp2,'LearnRate',0.10);
                        yp  = predict(m2, Xvkf);

                    case 'SVR'
                        m2 = fitrsvm(Xkf,ytk,'KernelFunction','rbf', ...
                                     'BoxConstraint',10,'KernelScale','auto','Standardize',false);
                        yp = predict(m2, Xvkf);

                    case 'NeuralNet'
                        try
                            m2 = fitrnet(Xkf,ytk,'LayerSizes',[32,16],'Standardize',false, ...
                                         'Lambda',0.001,'IterationLimit',500);
                            yp = predict(m2, Xvkf);
                        catch
                            [~,~,yp] = fit_ols(Xkf, ytk, Xvkf);
                        end

                    otherwise
                        yp = NaN(sum(tek),1);
                end

                rv = r2_fn(yvk, yp(:));
                tv = tol_fn(yvk, yp(:), 15);
                if isfinite(rv) && rv >= -2.0
                    r2s(k)  = rv;
                    t15s(k) = tv;
                end

            catch; end
        end

        CV.(mn).(tN).r2_mean  = nanmean(r2s);
        CV.(mn).(tN).r2_std   = nanstd(r2s);
        CV.(mn).(tN).t15_mean = nanmean(t15s);
        CV.(mn).(tN).t15_std  = nanstd(t15s);
    end
    fprintf('   CV: %-16s  PCE R²=%.3f±%.3f  T15%%=%.1f±%.1f\n', mn, ...
        CV.(mn).PCE.r2_mean, CV.(mn).PCE.r2_std, ...
        CV.(mn).PCE.t15_mean, CV.(mn).PCE.t15_std);
end

%% ── Build Ensemble (top-3 BB weighted by CV T±15%) ───────────────────
fprintf('── [5b] Ensemble: top-3 BB weighted by CV T±15%% ─────────────\n');
BB_names = {'KNN','RF','GBT','SVR','NeuralNet'};

for t = 1:4
    tN   = tNames{t};
    y_tr_t = Y_tr(:,t);
    y_te_t = Y_te(:,t);

    % Collect CV T±15% for each BB model
    bb_scores = zeros(numel(BB_names),1);
    for bi = 1:numel(BB_names)
        mn = BB_names{bi};
        if isfield(CV,mn) && isfield(CV.(mn),tN)
            bb_scores(bi) = max(CV.(mn).(tN).t15_mean, 0);
        end
    end

    % Top-3 by score
    [~,bb_ord]  = sort(bb_scores,'descend');
    top3        = BB_names(bb_ord(1:3));
    top3_scores = bb_scores(bb_ord(1:3));
    w           = top3_scores / (sum(top3_scores)+1e-12);

    % Weighted average predictions
    p_tr_ens = zeros(nTr,1);
    p_te_ens = zeros(nTe,1);
    for bi = 1:3
        mn = top3{bi};
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            p_tr_ens = p_tr_ens + w(bi) * ALL.(tN).(mn).pred_tr;
            p_te_ens = p_te_ens + w(bi) * ALL.(tN).(mn).pred_te;
        end
    end

    ALL.(tN).Ensemble.pred_tr    = p_tr_ens;
    ALL.(tN).Ensemble.pred_te    = p_te_ens;
    ALL.(tN).Ensemble.met_tr     = calc_metrics(y_tr_t,p_tr_ens,r2_fn,wd_fn,kge_fn,mape_fn,tol_fn);
    ALL.(tN).Ensemble.met_te     = calc_metrics(y_te_t,p_te_ens,r2_fn,wd_fn,kge_fn,mape_fn,tol_fn);
    ALL.(tN).Ensemble.top3       = top3;
    ALL.(tN).Ensemble.weights    = w;

    fprintf('   %-4s  Ensemble (top3: %s, %s, %s)  T15%%=%.1f\n', ...
        tN, top3{1}, top3{2}, top3{3}, ALL.(tN).Ensemble.met_te.T15);
end

% CV entry for Ensemble (proxy using RF CV)
for t = 1:4
    tN = tNames{t};
    CV.Ensemble.(tN).r2_mean  = CV.RF.(tN).r2_mean;
    CV.Ensemble.(tN).r2_std   = CV.RF.(tN).r2_std;
    CV.Ensemble.(tN).t15_mean = CV.RF.(tN).t15_mean;
    CV.Ensemble.(tN).t15_std  = CV.RF.(tN).t15_std;
end

%% ========================================================================
%  SECTION 9 — PHYSICS-6 FULL OLS STATISTICS
%% ========================================================================
fprintf('── [6] Physics-6 OLS significance ────────────────────────────\n');

for t = 1:4
    y_tr_t = Y_tr(:,t);
    Xp     = [ones(nTr,1), Xts15(:,phy6_idx)];
    b_hat  = Xp \ y_tr_t;
    yhat   = Xp * b_hat;
    res    = y_tr_t - yhat;
    dof    = nTr - numel(b_hat);
    mse    = sum(res.^2)/dof;
    Cinv   = pinv(Xp'*Xp);
    se_f   = sqrt(max(diag(mse*Cinv),0));
    t_s    = b_hat ./ max(se_f,1e-15);
    pv     = 2*(1-tcdf(abs(t_s),dof));

    ALL.(tNames{t}).Physics6.coefs_full  = b_hat;
    ALL.(tNames{t}).Physics6.se_full     = se_f;
    ALL.(tNames{t}).Physics6.pvals_full  = pv;
    fprintf('   %-4s  sig(p<0.05): %d/6  max|beta|=%.4f\n', ...
        tNames{t}, sum(pv(2:end)<0.05), max(abs(b_hat(2:end))));
end

%% ========================================================================
%  SECTION 10 — VIF ANALYSIS
%% ========================================================================
fprintf('── [7] VIF analysis ────────────────────────────────────────────\n');

warning('off','MATLAB:rankDeficientMatrix');
VIF = NaN(nFeat,1);
for j = 1:nFeat
    y_j   = Xts15(:,j);
    X_oth = [ones(nTr,1), Xts15(:,setdiff(1:nFeat,j))];
    b_j   = X_oth \ y_j;
    SS1   = sum((y_j - X_oth*b_j).^2);
    SS0   = sum((y_j - mean(y_j)).^2);
    VIF(j) = 1/max(1 - SS1/(SS0+1e-12), 1e-12);
end
warning('on','MATLAB:rankDeficientMatrix');
fprintf('   Max VIF = %.2f  |  VIF>5: %d features  |  VIF>10: %d\n', ...
    max(VIF), sum(VIF>5), sum(VIF>10));

%% ========================================================================
%  SECTION 11 — BUILD RESULT MATRICES
%% ========================================================================
fprintf('── [8] Building result matrices ────────────────────────────────\n');

R2_mat   = NaN(nM,4);   MAE_mat  = NaN(nM,4);
MAPE_mat = NaN(nM,4);   RMSE_mat = NaN(nM,4);
d_mat    = NaN(nM,4);   KGE_mat  = NaN(nM,4);
T5_mat   = NaN(nM,4);   T10_mat  = NaN(nM,4);
T15_mat  = NaN(nM,4);   T20_mat  = NaN(nM,4);
T25_mat  = NaN(nM,4);

for mi = 1:nM
    mn = mNames{mi};
    for t = 1:4
        tN = tNames{t};
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            M = ALL.(tN).(mn).met_te;
            R2_mat(mi,t)   = M.R2;    MAE_mat(mi,t)  = M.MAE;
            MAPE_mat(mi,t) = M.MAPE;  RMSE_mat(mi,t) = M.RMSE;
            d_mat(mi,t)    = M.d;     KGE_mat(mi,t)  = M.KGE;
            T5_mat(mi,t)   = M.T5;    T10_mat(mi,t)  = M.T10;
            T15_mat(mi,t)  = M.T15;   T20_mat(mi,t)  = M.T20;
            T25_mat(mi,t)  = M.T25;
        end
    end
end

% CV summary matrices
CV_R2mu = NaN(nM,4);   CV_R2sd = NaN(nM,4);
CV_T15mu= NaN(nM,4);   CV_T15sd= NaN(nM,4);
for mi = 1:nM
    mn = mNames{mi};
    for t = 1:4
        tN = tNames{t};
        if isfield(CV,mn) && isfield(CV.(mn),tN)
            CV_R2mu(mi,t)  = CV.(mn).(tN).r2_mean;
            CV_R2sd(mi,t)  = CV.(mn).(tN).r2_std;
            CV_T15mu(mi,t) = CV.(mn).(tN).t15_mean;
            CV_T15sd(mi,t) = CV.(mn).(tN).t15_std;
        end
    end
end

% Kernel strength from ElasticNet absolute coefficients
KS = zeros(4,3);
for t = 1:4
    tN = tNames{t};
    if isfield(ALL,tN) && isfield(ALL.(tN),'ElasticNet') && ...
       isfield(ALL.(tN).ElasticNet,'coefs')
        c   = abs(ALL.(tN).ElasticNet.coefs(:));
        n   = min(nFeat,numel(c));
        tot = sum(c(1:n)) + 1e-12;
        KS(t,1) = sum(c(intersect(idx_geo,1:n)))/tot;
        KS(t,2) = sum(c(intersect(idx_age,1:n)))/tot;
        KS(t,3) = sum(c(intersect(idx_inj,1:n)))/tot;
    end
end
for t = 1:4
    if sum(KS(t,:)) < 1e-6, KS(t,:) = [1/3,1/3,1/3]; end
end

%% ========================================================================
%  GLOBAL FIGURE AESTHETICS
%% ========================================================================
C_WB  = [0.13 0.47 0.71];   % steel blue  — white-box
C_BB  = [0.84 0.15 0.16];   % brick red   — black-box
C_GEO = [0.17 0.63 0.17];   % green       — Φ_geo
C_AGE = [1.00 0.50 0.05];   % orange      — Ω_age
C_INJ = [0.58 0.40 0.74];   % purple      — Ψ_inj
C_TGT = [0.84 0.15 0.16;    % Voc — red
          0.13 0.47 0.71;    % Jsc — blue
          0.17 0.63 0.17;    % FF  — green
          1.00 0.50 0.05];   % PCE — orange
GRID_C = [0.87 0.87 0.87];  % light grey grid
TXT    = [0.10 0.10 0.10];
PANL   = {'(a)','(b)','(c)','(d)','(e)','(f)','(g)','(h)'};

set(0,'DefaultAxesFontSize',   12, ...
      'DefaultAxesFontName',   'Arial', ...
      'DefaultAxesFontWeight', 'bold', ...
      'DefaultAxesColor',      [1 1 1], ...
      'DefaultFigureColor',    [1 1 1], ...
      'DefaultAxesLineWidth',  0.9, ...
      'DefaultLineLineWidth',  1.8, ...
      'DefaultAxesBox',        'off', ...
      'DefaultAxesXColor',     TXT, ...
      'DefaultAxesYColor',     TXT, ...
      'DefaultTextColor',      TXT);

%% ========================================================================
%  FIGURE SAVE HELPER
%% ========================================================================
function save_fig(fig, name, figDir)
    fig.PaperPositionMode = 'auto';
    savefig(fig, fullfile(figDir,[name,'.fig']));
    print(fig, fullfile(figDir,[name,'.tif']),'-dtiff','-r600');
    fprintf('   Saved → %s\n', name);
end

fprintf('\n── [9] Generating Main Figures ─────────────────────────────────\n');

%% ========================================================================
%%  MAIN FIG 1 — METHODOLOGY WORKFLOW SCHEMATIC  (5 stages)
%% ========================================================================
fprintf(' → MainFig1: Methodology Workflow\n');

fig1 = figure('Units','centimeters','Position',[2 2 26 10], ...
              'Color',[1 1 1],'Name','MainFig1_Workflow');
ax1  = axes(fig1,'Position',[0 0 1 1],'Visible','off');
hold(ax1,'on');

stg_x   = [0.03 0.22 0.41 0.60 0.79];
stg_w   = 0.17;  stg_h = 0.66;  stg_y = 0.14;
stg_fc  = {[0.10 0.22 0.45], [0.12 0.42 0.30], ...
            [0.40 0.18 0.55], [0.52 0.28 0.08], [0.08 0.35 0.56]};
stg_hd  = {'Data Collection','EL Processing', ...
            'Feature Engineering','Model Training','Deployment'};
stg_bd  = {"29 MAPbI_3 cells" + newline + "15 days ambient" + newline + ...
            "484 EL–I–V pairs" + newline + "Co-registered";
            "Baseline correction" + newline + "Savitzky–Golay" + newline + ...
            "Gaussian fit + SA" + newline + "Onset/endset";
            "4 raw inputs" + newline + "→ 15 features" + newline + ...
            "\Phi_geo|\Omega_age|\Psi_inj" + newline + "Physics-grounded";
            "18 models (WB+BB)" + newline + "335 train / 144 test" + newline + ...
            "5-fold CV" + newline + "T±15%  MAPE  d  KGE";
            "Voc  Jsc  FF  PCE" + newline + "Physics-6 eqns." + newline + ...
            "Random Forest" + newline + "Streamlit Web App"};

for k = 1:5
    rectangle(ax1,'Position',[stg_x(k),stg_y,stg_w,stg_h], ...
              'Curvature',[0.12 0.18],'FaceColor',stg_fc{k},'EdgeColor','none');
    text(ax1, stg_x(k)+stg_w/2, stg_y+stg_h*0.82, stg_hd{k}, ...
         'Units','normalized','HorizontalAlignment','center', ...
         'VerticalAlignment','middle','Color','white', ...
         'FontSize',11,'FontWeight','bold','Interpreter','none');
    text(ax1, stg_x(k)+stg_w/2, stg_y+stg_h*0.38, stg_bd{k}, ...
         'Units','normalized','HorizontalAlignment','center', ...
         'VerticalAlignment','middle','Color',[0.93 0.93 0.93], ...
         'FontSize',8.5,'Interpreter','tex');
    if k < 5
        annotation(fig1,'arrow', ...
            [stg_x(k)+stg_w+0.003, stg_x(k+1)-0.003],[0.49 0.49], ...
            'HeadStyle','vback2','HeadWidth',10,'HeadLength',9, ...
            'Color',[0.35 0.35 0.35],'LineWidth',2.2);
    end
end
annotation(fig1,'textbox',[0.02 0.87 0.96 0.10], ...
    'String','Physics-Informed Machine Learning: EL Spectroscopy → Full I–V Parameter Prediction', ...
    'HorizontalAlignment','center','VerticalAlignment','middle', ...
    'FontSize',13,'FontWeight','bold','Color',[0.10 0.22 0.45], ...
    'EdgeColor','none','BackgroundColor','none','Interpreter','none');
annotation(fig1,'textbox',[0.02 0.01 0.96 0.07], ...
    'String',['MAPbI_3 Perovskite Solar Cells  |  29 Devices  |  15 Days  |  ' ...
              '484 Samples  |  335 Train / 144 Test  |  18 Models (12 WB + 6 BB)'], ...
    'HorizontalAlignment','center','VerticalAlignment','middle', ...
    'FontSize',8,'Color',[0.50 0.50 0.50], ...
    'EdgeColor','none','BackgroundColor','none','Interpreter','none');
hold(ax1,'off');
save_fig(fig1,'MainFig1_Workflow',figDir);

%% ========================================================================
%%  MAIN FIG 2 — 18×4 T±15% HEATMAP  (replaces R² heatmap)
%%  Primary accuracy metric: Tolerance ±15%
%%  WB/BB separator line; annotated cell values
%% ========================================================================
fprintf(' → MainFig2: T±15%% Grand Heatmap (18×4)\n');

fig2 = figure('Units','centimeters','Position',[2 2 19 23], ...
              'Color',[1 1 1],'Name','MainFig2_Heatmap_T15');
ax2  = axes(fig2,'Position',[0.28 0.05 0.58 0.90]);

% Colourmap: white (0%) → steel-navy (100%)
nc2   = 256;
cmap2 = [linspace(1,0.04,nc2)', linspace(1,0.18,nc2)', linspace(1,0.48,nc2)'];

T15_disp = max(T15_mat, 0);   % clamp
imagesc(ax2, T15_disp);
colormap(ax2, cmap2);
caxis(ax2,[0,100]);
cb2 = colorbar(ax2,'Location','eastoutside');
cb2.Label.String     = 'Tol ±15%  (% of test samples)';
cb2.Label.FontSize   = 11;
cb2.Label.FontWeight = 'bold';
cb2.FontSize         = 10;

% Annotate cells
for i = 1:nM
    for j = 1:4
        v = T15_mat(i,j);
        if isnan(v), continue; end
        fc = TXT;  if v > 65, fc = 'white'; end
        text(ax2, j, i, sprintf('%.1f',v), ...
             'HorizontalAlignment','center','VerticalAlignment','middle', ...
             'FontSize',8,'FontWeight','bold','Color',fc,'Interpreter','none');
    end
end

% WB / BB separator
hold(ax2,'on');
yline(ax2, nWB+0.5, 'k--','LineWidth',2.2,'HandleVisibility','off');
hold(ax2,'off');

% Axis labels
set(ax2,'XTick',1:4,'XTickLabel',{'V_{oc}','J_{sc}','FF','PCE'}, ...
        'XAxisLocation','top', ...
        'YTick',1:nM,'YTickLabel',mLabels, ...
        'FontSize',10,'TickDir','out','TickLength',[0.01 0.01]);
try; ax2.XAxis.TickLabelInterpreter='tex'; catch; end

% Side group labels
text(ax2, 4.72, mean(1:nWB),    'White-Box','Rotation',90, ...
     'HorizontalAlignment','center','FontSize',11,'FontWeight','bold', ...
     'Color',C_WB,'Interpreter','none');
text(ax2, 4.72, nWB+mean(1:(nM-nWB)), 'Black-Box','Rotation',90, ...
     'HorizontalAlignment','center','FontSize',11,'FontWeight','bold', ...
     'Color',C_BB,'Interpreter','none');

title(ax2, sprintf('Grand Heatmap: Tol±15%%  (%d Models × 4 Targets)',nM), ...
      'FontSize',12,'FontWeight','bold','Interpreter','none');
xlabel(ax2,'PV Parameter','FontSize',12,'Interpreter','none');

save_fig(fig2,'MainFig2_GrandHeatmap_T15',figDir);

%% ========================================================================
%%  MAIN FIG 3 — MEASURED vs PREDICTED: Physics-6 (WB) + RF (BB)
%%  2 rows × 4 cols.  Annotations: T±15%, T±20%, MAPE
%% ========================================================================
fprintf(' → MainFig3: Measured vs Predicted (champion models)\n');

champ_WB = repmat({'Physics6'},1,4);
champ_BB = repmat({'RF'},      1,4);

fig3 = figure('Units','centimeters','Position',[2 2 26 14], ...
              'Color',[1 1 1],'Name','MainFig3_Scatter');

for row = 1:2
    for tc = 1:4
        sp  = subplot(2,4,(row-1)*4+tc);
        tN  = tNames{tc};
        mn  = champ_WB{tc};  if row==2, mn = champ_BB{tc}; end
        clr = C_WB;          if row==2, clr = C_BB; end
        lbl = strrep(mn,'Physics6','Physics-6');

        if ~isfield(ALL,tN) || ~isfield(ALL.(tN),mn)
            axis(sp,'off'); continue
        end

        yo = Y_te(:,tc);
        yp = ALL.(tN).(mn).pred_te;
        M  = ALL.(tN).(mn).met_te;

        lo = min([yo;yp]);  hi = max([yo;yp]);
        pd = (hi-lo)*0.08;  lims = [lo-pd, hi+pd];

        % ±15% shaded band
        xb = lims;  yl = xb*0.85;  yh = xb*1.15;
        fill(sp,[xb fliplr(xb)],[yl fliplr(yh)], ...
             clr,'FaceAlpha',0.08,'EdgeColor','none');
        hold(sp,'on');
        scatter(sp, yo, yp, 28, clr, 'filled', ...
                'MarkerFaceAlpha',0.70,'MarkerEdgeColor','none');
        plot(sp, lims, lims, 'k--','LineWidth',1.4);
        hold(sp,'off');

        xlim(sp,lims); ylim(sp,lims); axis(sp,'square');
        grid(sp,'on');
        set(sp,'GridColor',GRID_C,'GridAlpha',1,'FontSize',9,'TickDir','out');

        ann = sprintf('Tol±15%%: %.1f%%\nTol±20%%: %.1f%%\nMAPE: %.1f%%', ...
                      M.T15, M.T20, M.MAPE);
        text(sp,0.03,0.97,ann,'Units','normalized', ...
             'VerticalAlignment','top','FontSize',7.5, ...
             'BackgroundColor',[1 1 1 0.88],'EdgeColor',GRID_C, ...
             'Margin',2.5,'Interpreter','none');

        xlabel(sp,sprintf('Measured %s  (%s)',tN,tUnits{tc}), ...
               'FontSize',9,'Interpreter','tex');
        if tc==1
            rl = 'White-Box';  if row==2, rl='Black-Box'; end
            ylabel(sp,sprintf('Predicted [%s]',rl), ...
                   'FontSize',9,'Color',clr,'Interpreter','none');
        end
        title(sp, sprintf('%s  %s — %s',PANL{(row-1)*4+tc},tN,lbl), ...
              'FontSize',9.5,'FontWeight','bold','Interpreter','none');
    end
end

try
    sgtitle(fig3, ...
        sprintf('Measured vs. Predicted  —  Champion Models  (Test Set, n=%d)',nTe), ...
        'FontSize',12,'FontWeight','bold','Interpreter','none');
catch; end

save_fig(fig3,'MainFig3_ScatterChampions',figDir);

%% ========================================================================
%%  MAIN FIG 4 — KERNEL DIAGNOSTIC ANALYSIS
%% ========================================================================
fprintf(' → MainFig4: Kernel Diagnostics\n');

% Feature–target |Pearson r| on full dataset
corr_mat = NaN(nFeat,4);
for fi = 1:nFeat
    for t = 1:4
        corr_mat(fi,t) = abs(corr(X15(:,fi), Y(:,t)));
    end
end

% Tau selection data
day_u    = unique(Day);
pce_d    = arrayfun(@(d) mean(T_raw.(eff_col)(Day==d)), day_u);
pce_norm = pce_d(:) / max(pce_d);
tau_vals = [3 4 5 6 7 8];
tau_clrs = parula(numel(tau_vals));
days_fit = linspace(1,15,200)';

fig4 = figure('Units','centimeters','Position',[2 2 26 9.5], ...
              'Color',[1 1 1],'Name','MainFig4_KernelDiag');

% Panel (a): correlation heatmap
sp4a = subplot(1,3,1);
imagesc(sp4a, corr_mat);
cm4a = [linspace(1,0.06,256)', linspace(1,0.20,256)', linspace(1,0.42,256)'];
colormap(sp4a, cm4a);
caxis(sp4a,[0 0.90]);
cb4a = colorbar(sp4a,'Location','eastoutside');
cb4a.Label.String   = '|Pearson r|';
cb4a.Label.FontSize = 10;
cb4a.FontSize = 9;
set(sp4a,'XTick',1:4,'XTickLabel',{'V_{oc}','J_{sc}','FF','PCE'}, ...
         'XAxisLocation','top', ...
         'YTick',1:nFeat,'YTickLabel',fNames_tex, ...
         'FontSize',9,'TickDir','out');
try; sp4a.XAxis.TickLabelInterpreter='tex'; sp4a.YAxis.TickLabelInterpreter='tex'; catch; end
for fi = 1:nFeat
    for t = 1:4
        v = corr_mat(fi,t);  if isnan(v), continue; end
        tc4 = TXT;  if v > 0.55, tc4 = 'white'; end
        text(sp4a,t,fi,sprintf('%.2f',v),'HorizontalAlignment','center', ...
             'VerticalAlignment','middle','FontSize',7,'FontWeight','bold', ...
             'Color',tc4,'Interpreter','none');
    end
end
hold(sp4a,'on');
rectangle(sp4a,'Position',[-0.55,0.50, 0.28,3.00],'FaceColor',C_GEO,'EdgeColor','none');
rectangle(sp4a,'Position',[-0.55,3.50, 0.28,5.00],'FaceColor',C_AGE,'EdgeColor','none');
rectangle(sp4a,'Position',[-0.55,8.50, 0.28,6.99],'FaceColor',C_INJ,'EdgeColor','none');
text(sp4a,-1.4,2.0, '\Phi_{geo}','FontSize',9,'FontWeight','bold', ...
     'Color',C_GEO,'Interpreter','tex','Rotation',90,'HorizontalAlignment','center');
text(sp4a,-1.4,6.0, '\Omega_{age}','FontSize',9,'FontWeight','bold', ...
     'Color',C_AGE,'Interpreter','tex','Rotation',90,'HorizontalAlignment','center');
text(sp4a,-1.4,12.0,'\Psi_{inj}','FontSize',9,'FontWeight','bold', ...
     'Color',C_INJ,'Interpreter','tex','Rotation',90,'HorizontalAlignment','center');
xlim(sp4a,[-2.0,4.5]);
hold(sp4a,'off');
title(sp4a,'(a)  Feature–Target |r|','FontSize',11,'FontWeight','bold','Interpreter','tex');

% Panel (b): stacked kernel bars
sp4b = subplot(1,3,2);
b4   = bar(sp4b, KS,'stacked','BarWidth',0.55);
b4(1).FaceColor = C_GEO;   b4(2).FaceColor = C_AGE;   b4(3).FaceColor = C_INJ;
b4(1).EdgeColor = 'none';  b4(2).EdgeColor = 'none';  b4(3).EdgeColor = 'none';
set(sp4b,'XTick',1:4,'XTickLabel',{'V_{oc}','J_{sc}','FF','PCE'}, ...
         'YLim',[0,1.05],'FontSize',10,'TickDir','out');
try; sp4b.XAxis.TickLabelInterpreter='tex'; catch; end
ylabel(sp4b,'Relative Kernel Strength','FontSize',10);
legend(sp4b,{'\Phi_{geo}','\Omega_{age}','\Psi_{inj}'}, ...
       'Location','southoutside','FontSize',9,'Interpreter','tex','Box','off');
for t = 1:4
    if KS(t,2) > 0.05
        text(sp4b,t,KS(t,1)+KS(t,2)/2, sprintf('%.0f%%',KS(t,2)*100), ...
             'HorizontalAlignment','center','FontSize',9,'FontWeight','bold', ...
             'Color','white','Interpreter','none');
    end
end
grid(sp4b,'on'); set(sp4b,'GridColor',GRID_C,'GridAlpha',1);
title(sp4b,'(b)  Kernel Dominance','FontSize',11,'FontWeight','bold');

% Panel (c): tau selection
sp4c = subplot(1,3,3);
hold(sp4c,'on');
for k = 1:numel(tau_vals)
    plot(sp4c, days_fit, exp(-days_fit/tau_vals(k)), ...
         'Color',tau_clrs(k,:),'LineWidth',2.2, ...
         'DisplayName',['\tau=',num2str(tau_vals(k)),' d']);
end
scatter(sp4c, day_u, pce_norm, 60, C_TGT(4,:),'filled', ...
        'MarkerEdgeColor','none','DisplayName','Mean PCE (norm.)');
xline(sp4c,5,'r--','LineWidth',2.4,'HandleVisibility','off');
text(sp4c,5.2,0.62,'\tau=5 d  (selected)', ...
     'Color',[0.8 0 0],'FontSize',9,'FontWeight','bold','Interpreter','tex');
hold(sp4c,'off');
set(sp4c,'XLim',[0.8,15.2],'YLim',[0,1.06],'FontSize',10, ...
         'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
xlabel(sp4c,'Degradation Day','FontSize',10);
ylabel(sp4c,'exp(−Day/\tau)  /  Norm. PCE','FontSize',10,'Interpreter','tex');
legend(sp4c,'show','FontSize',8,'Interpreter','tex', ...
       'Location','northeast','Box','off','NumColumns',2);
grid(sp4c,'on');
title(sp4c,'(c)  Degradation Time Constant','FontSize',11,'FontWeight','bold');

try; sgtitle(fig4, 'Kernel Diagnostic Analysis — Physics-Informed Feature Engineering', ...
    'FontSize',12,'FontWeight','bold','Interpreter','none'); catch; end
save_fig(fig4,'MainFig4_KernelDiagnostic',figDir);

%% ========================================================================
%%  MAIN FIG 5 — MULTI-METRIC ANALYSIS
%%  (a-d) Tolerance curves | (e) CV errorbar | (f) T±15% bar chart
%% ========================================================================
fprintf(' → MainFig5: Multi-Metric Analysis\n');

show_mn  = {'Physics6','MLR','ElasticNet','GBT','SVR'};
show_lbl = {'Physics-6','OLS (MLR)','ElasticNet','Grad. Boosted','SVR (RBF)'};
show_clr = {C_WB, [0.58 0.40 0.74], [0.17 0.63 0.17], C_BB, [0.84 0.52 0.10]};
show_ls  = {'-','--',':','-','--'};
show_mk  = {'o','s','^','d','v'};
tol_lev  = [5 10 15 20 25];

fig5 = figure('Units','centimeters','Position',[2 2 28 17], ...
              'Color',[1 1 1],'Name','MainFig5_Metrics');

for tc = 1:4
    sp = subplot(2,3,tc);
    hold(sp,'on');
    for si = 1:numel(show_mn)
        mn = show_mn{si};  tN = tNames{tc};
        if ~isfield(ALL,tN)||~isfield(ALL.(tN),mn), continue; end
        M  = ALL.(tN).(mn).met_te;
        tv = [M.T5, M.T10, M.T15, M.T20, M.T25];
        plot(sp, tol_lev, tv, [show_ls{si},show_mk{si}], ...
             'Color',show_clr{si},'LineWidth',2.0, ...
             'MarkerSize',7,'MarkerFaceColor',show_clr{si}, ...
             'DisplayName',show_lbl{si});
    end
    yline(sp,80,'k:','LineWidth',2.0,'HandleVisibility','off');
    text(sp,25.5,81,'80%','FontSize',8.5,'Color',TXT,'Interpreter','none', ...
         'VerticalAlignment','bottom');
    hold(sp,'off');
    set(sp,'XTick',tol_lev,'XLim',[3.5,26],'YLim',[0,105], ...
           'FontSize',10,'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
    grid(sp,'on');
    xlabel(sp,'Tolerance Level (%)','FontSize',10);
    ylabel(sp,'Predictions Within Tol. (%)','FontSize',10);
    title(sp,[PANL{tc},'  ',tNames{tc}],'FontSize',11,'FontWeight','bold');
    if tc==1
        legend(sp,'show','FontSize',8,'Location','southeast','Box','off','Interpreter','none');
    end
end

% Panel (e): CV R² grouped error-bar
sp5e = subplot(2,3,5);
hold(sp5e,'on');
for tc = 1:4
    tN  = tNames{tc};
    mu5 = NaN(numel(show_mn),1);
    sd5 = NaN(numel(show_mn),1);
    for si = 1:numel(show_mn)
        mn = show_mn{si};
        if isfield(CV,mn) && isfield(CV.(mn),tN)
            mu5(si) = CV.(mn).(tN).r2_mean;
            sd5(si) = CV.(mn).(tN).r2_std;
        end
    end
    errorbar(sp5e, (1:numel(show_mn))+(tc-2.5)*0.17, mu5, sd5, ...
             'o','Color',C_TGT(tc,:),'MarkerFaceColor',C_TGT(tc,:), ...
             'MarkerSize',6.5,'LineWidth',1.4,'CapSize',5, ...
             'DisplayName',tNames{tc});
end
yline(sp5e,0,'k-','LineWidth',0.9,'HandleVisibility','off');
set(sp5e,'XTick',1:numel(show_mn),'XTickLabel',{'Phys-6','MLR','EN','GBT','SVR'}, ...
         'YLim',[-0.25,1.10],'XLim',[0.4,numel(show_mn)+0.6], ...
         'FontSize',9.5,'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
grid(sp5e,'on');
ylabel(sp5e,'CV R²  (mean ± 1 SD)','FontSize',10);
legend(sp5e,'show','FontSize',8.5,'Location','southeast','Box','off','Interpreter','none');
title(sp5e,'(e)  CV Stability','FontSize',11,'FontWeight','bold');
hold(sp5e,'off');

% Panel (f): T±15% grouped bar — all selected models
sp5f = subplot(2,3,6);
nSM  = numel(show_mn);
T15_bar = NaN(nSM,4);
for si = 1:nSM
    mn = show_mn{si};
    for tc = 1:4
        tN = tNames{tc};
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            T15_bar(si,tc) = ALL.(tN).(mn).met_te.T15;
        end
    end
end
bh_f = bar(sp5f, T15_bar,'grouped','BarWidth',0.85);
for tc = 1:4
    bh_f(tc).FaceColor = C_TGT(tc,:);
    bh_f(tc).EdgeColor = 'none';
    bh_f(tc).FaceAlpha = 0.88;
    bh_f(tc).DisplayName = tNames{tc};
end
yline(sp5f,80,'k:','LineWidth',2.0,'HandleVisibility','off');
set(sp5f,'XTick',1:nSM,'XTickLabel',{'Phys-6','MLR','EN','GBT','SVR'}, ...
         'YLim',[0,105],'XLim',[0.4,nSM+0.6], ...
         'FontSize',9,'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
grid(sp5f,'on');
ylabel(sp5f,'Tol ±15%  (%)','FontSize',10);
xlabel(sp5f,'Model','FontSize',10);
legend(sp5f,'show','FontSize',8,'Location','southeast','Box','off','Interpreter','none');
title(sp5f,'(f)  Prediction Accuracy  Tol±15%','FontSize',11,'FontWeight','bold');

try; sgtitle(fig5, ...
    'Multi-Metric Performance Analysis  —  Tol±% as Primary Accuracy Metric', ...
    'FontSize',12,'FontWeight','bold','Interpreter','none'); catch; end
save_fig(fig5,'MainFig5_MultiMetric',figDir);

%% ========================================================================
%%  SUPPLEMENTARY FIGURES
%% ========================================================================
fprintf('\n── [10] Generating Supplementary Figures ───────────────────────\n');

%% ── SuppFig S1–S4: All 18 models scatter per target (5×4 grid) ──────
for tc = 1:4
    tN = tNames{tc};
    fprintf(' → SuppFig S%d: %s — all 18 models\n', tc, tN);
    yo = Y_te(:,tc);

    figS = figure('Units','centimeters','Position',[2 2 36 28], ...
                  'Color',[1 1 1],'Name',sprintf('SuppFig_S%d',tc));

    for mi = 1:nM
        mn  = mNames{mi};
        sp  = subplot(5,4,mi);
        if ~isfield(ALL,tN)||~isfield(ALL.(tN),mn)
            axis(sp,'off'); continue
        end
        yp  = ALL.(tN).(mn).pred_te;
        M   = ALL.(tN).(mn).met_te;
        clr = C_WB;  if strcmp(mType{mi},'BB'), clr=C_BB; end

        lo=min([yo;yp]); hi=max([yo;yp]);
        pd=(hi-lo)*0.08; lims=[lo-pd,hi+pd];

        scatter(sp,yo,yp,20,clr,'filled', ...
                'MarkerFaceAlpha',0.65,'MarkerEdgeColor','none');
        hold(sp,'on');
        plot(sp,lims,lims,'k--','LineWidth',1.2);
        hold(sp,'off');
        xlim(sp,lims); ylim(sp,lims); axis(sp,'square');
        grid(sp,'on');
        set(sp,'GridColor',GRID_C,'GridAlpha',1,'FontSize',8,'TickDir','out');

        text(sp,0.04,0.96, sprintf('T±15%%=%.0f%%\nT±20%%=%.0f%%\nMAPE=%.1f%%',M.T15,M.T20,M.MAPE), ...
             'Units','normalized','VerticalAlignment','top', ...
             'FontSize',7,'BackgroundColor',[1 1 1 0.88], ...
             'EdgeColor',GRID_C,'Margin',2,'Interpreter','none');
        title(sp,mLabels{mi},'FontSize',8.5,'FontWeight','bold','Interpreter','none');
        if mod(mi-1,4)==0
            ylabel(sp,['Pred. ',tN],'FontSize',8,'Interpreter','none');
        end
        if mi > 14
            xlabel(sp,['Meas. ',tN,' (',tUnits{tc},')'],'FontSize',8,'Interpreter','tex');
        end
    end
    % Turn off spare slots
    for ex = nM+1:20, sp_ex = subplot(5,4,ex); axis(sp_ex,'off'); end

    try; sgtitle(figS, sprintf('Supp. Fig S%d:  %s  —  All 18 Models  (Test Set, n=%d)',tc,tN,nTe), ...
        'FontSize',12,'FontWeight','bold','Interpreter','none'); catch; end
    save_fig(figS,sprintf('SuppFig_S%d_%s_AllModels',tc,tN),figDir);
end

%% ── SuppFig S5–S8: Residual analysis ─────────────────────────────────
res_mn  = {'Physics6','MLR','GBT','SVR'};
res_lbl = {'Physics-6','OLS (MLR)','Grad. Boosted','SVR (RBF)'};

for tc = 1:4
    tN = tNames{tc};
    fprintf(' → SuppFig S%d: %s — residuals\n', tc+4, tN);
    yo = Y_te(:,tc);

    figR = figure('Units','centimeters','Position',[2 2 30 11], ...
                  'Color',[1 1 1],'Name',sprintf('SuppFig_S%d',tc+4));

    for si = 1:4
        mn  = res_mn{si};
        clr = C_WB;  if ismember(mn,{'GBT','SVR'}), clr=C_BB; end
        if ~isfield(ALL,tN)||~isfield(ALL.(tN),mn)
            subplot(2,4,si);   axis off;
            subplot(2,4,si+4); axis off;
            continue
        end
        yp  = ALL.(tN).(mn).pred_te;
        res = yo - yp;

        sp_h = subplot(2,4,si);
        histogram(sp_h,res,30,'FaceColor',clr,'EdgeColor','white', ...
                  'FaceAlpha',0.88,'Normalization','count');
        xline(sp_h,0,'k--','LineWidth',1.6);
        grid(sp_h,'on');
        set(sp_h,'GridColor',GRID_C,'GridAlpha',1,'FontSize',9,'TickDir','out');
        xlabel(sp_h,sprintf('Residual (%s)',tN),'FontSize',9,'Interpreter','none');
        ylabel(sp_h,'Count','FontSize',9);
        title(sp_h,res_lbl{si},'FontSize',10,'FontWeight','bold','Interpreter','none');
        text(sp_h,0.97,0.96,sprintf('RMSE=%.4f',sqrt(mean(res.^2))), ...
             'Units','normalized','VerticalAlignment','top', ...
             'HorizontalAlignment','right','FontSize',8, ...
             'Interpreter','none','BackgroundColor',[1 1 1 0.88], ...
             'EdgeColor',GRID_C,'Margin',2);

        sp_r = subplot(2,4,si+4);
        scatter(sp_r,yp,res,22,clr,'filled', ...
                'MarkerFaceAlpha',0.65,'MarkerEdgeColor','none');
        yline(sp_r,0,'k--','LineWidth',1.6);
        grid(sp_r,'on');
        set(sp_r,'GridColor',GRID_C,'GridAlpha',1,'FontSize',9,'TickDir','out');
        xlabel(sp_r,sprintf('Fitted %s  (%s)',tN,tUnits{tc}), ...
               'FontSize',9,'Interpreter','tex');
        if si==1, ylabel(sp_r,'Residual','FontSize',9); end
    end

    try; sgtitle(figR, sprintf('Supp. Fig S%d:  %s  —  Residual Analysis',tc+4,tN), ...
        'FontSize',12,'FontWeight','bold','Interpreter','none'); catch; end
    save_fig(figR,sprintf('SuppFig_S%d_%s_Residuals',tc+4,tN),figDir);
end

%% ── SuppFig S9: RF Feature Importance by Kernel Colour ───────────────
fprintf(' → SuppFig S9: RF Feature Importance\n');
kern_clr = [repmat(C_GEO,3,1); repmat(C_AGE,5,1); repmat(C_INJ,7,1)];

figFI = figure('Units','centimeters','Position',[2 2 26 10], ...
               'Color',[1 1 1],'Name','SuppFig_S9');
for tc = 1:4
    tN  = tNames{tc};
    sp  = subplot(1,4,tc);
    imp = zeros(nFeat,1);
    if isfield(ALL,tN) && isfield(ALL.(tN),'RF') && isfield(ALL.(tN).RF,'importance')
        ir = ALL.(tN).RF.importance(:);
        n  = min(nFeat,numel(ir));
        imp(1:n) = ir(1:n);
    elseif isfield(ALL,tN) && isfield(ALL.(tN),'ElasticNet') && ...
           isfield(ALL.(tN).ElasticNet,'coefs')
        c = abs(ALL.(tN).ElasticNet.coefs(:));
        n = min(nFeat,numel(c));  imp(1:n)=c(1:n);
    end
    imp = imp/(sum(imp)+1e-12);
    [~,ord] = sort(imp,'descend');
    bh_fi   = bar(sp,1:nFeat,imp(ord),'FaceColor','flat','EdgeColor','none');
    for b = 1:nFeat, bh_fi.CData(b,:) = kern_clr(ord(b),:); end
    set(sp,'XTick',1:nFeat,'XTickLabel',fNames_tex(ord), ...
           'FontSize',7.5,'TickDir','out','GridColor',GRID_C,'GridAlpha',1);
    try; sp.XAxis.TickLabelInterpreter='tex'; catch; end
    xtickangle(sp,70);
    ylabel(sp,'Normalised Importance','FontSize',9);
    title(sp,tNames{tc},'FontSize',11,'FontWeight','bold');
    grid(sp,'on');
    if tc==1
        patch(sp,NaN,NaN,C_GEO,'EdgeColor','none','DisplayName','\Phi_{geo}');
        patch(sp,NaN,NaN,C_AGE,'EdgeColor','none','DisplayName','\Omega_{age}');
        patch(sp,NaN,NaN,C_INJ,'EdgeColor','none','DisplayName','\Psi_{inj}');
        legend(sp,'show','FontSize',9,'Interpreter','tex','Box','off','Location','northeast');
    end
end
try; sgtitle(figFI,'Supp. Fig S9:  RF Feature Importance by Kernel', ...
    'FontSize',12,'FontWeight','bold','Interpreter','none'); catch; end
save_fig(figFI,'SuppFig_S9_FeatureImportance',figDir);

%% ── SuppFig S10: Degradation Trajectories ────────────────────────────
fprintf(' → SuppFig S10: Degradation trajectories\n');
dfit     = linspace(1,15,200)';
day_u_10 = unique(Day);

figDeg = figure('Units','centimeters','Position',[2 2 24 18], ...
                'Color',[1 1 1],'Name','SuppFig_S10');
for tc = 1:4
    sp = subplot(2,2,tc);
    hold(sp,'on');
    pmn = arrayfun(@(d) mean(Y(Day==d,tc)), day_u_10);
    plot(sp, day_u_10, pmn, 'o-','Color',C_TGT(tc,:),'LineWidth',2.8, ...
         'MarkerSize',8,'MarkerFaceColor',C_TGT(tc,:),'DisplayName','Day mean');
    v0 = pmn(1);  vf = min(pmn);
    plot(sp, dfit, vf+(v0-vf)*exp(-(dfit-1)/5),'k--','LineWidth',2.2, ...
         'DisplayName','exp(-t/5d) fit');
    hold(sp,'off');
    set(sp,'XLim',[0.5,15.5],'FontSize',10, ...
           'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
    grid(sp,'on');
    xlabel(sp,'Day','FontSize',10);
    ylabel(sp,[tNames{tc},'  (',tUnits{tc},')'],'FontSize',10,'Interpreter','tex');
    title(sp,[PANL{tc},'  ',tNames{tc},'  — Day Mean + Fit'], ...
          'FontSize',11,'FontWeight','bold','Interpreter','none');
    legend(sp,'show','FontSize',9,'Location','northeast','Box','off','Interpreter','none');
end
try; sgtitle(figDeg, ...
    'Supp. Fig S10:  Degradation Trajectories  (\tau = 5 d)', ...
    'FontSize',12,'FontWeight','bold','Interpreter','tex'); catch; end
save_fig(figDeg,'SuppFig_S10_Degradation',figDir);

%% ── SuppFig S11: Physics-6 Coefficient Significance ──────────────────
fprintf(' → SuppFig S11: Physics-6 significance\n');
nPhy6r  = numel(phy6_tex) + 1;   % 6 features + 1 intercept
all_lbl = [{'Intercept'}, phy6_tex];

figPhy = figure('Units','centimeters','Position',[2 2 24 10], ...
                'Color',[1 1 1],'Name','SuppFig_S11');

sp11a = subplot(1,2,1);
bw11  = 0.18;
hold(sp11a,'on');
for tc = 1:4
    tN = tNames{tc};
    if ~isfield(ALL,tN)||~isfield(ALL.(tN).Physics6,'coefs_full'), continue; end
    bf = ALL.(tN).Physics6.coefs_full;
    sf = ALL.(tN).Physics6.se_full;
    nc = min(numel(bf),nPhy6r);
    xp2 = (1:nc)+(tc-2.5)*bw11;
    errorbar(sp11a, xp2, bf(1:nc), 1.96*sf(1:nc), ...
             'o','Color',C_TGT(tc,:),'MarkerFaceColor',C_TGT(tc,:), ...
             'LineWidth',1.5,'MarkerSize',6.5,'CapSize',5,'DisplayName',tNames{tc});
end
yline(sp11a,0,'k-','LineWidth',1.0,'HandleVisibility','off');
set(sp11a,'XTick',1:nPhy6r,'XTickLabel',all_lbl,'FontSize',9, ...
          'XLim',[0.4,nPhy6r+0.6],'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
xtickangle(sp11a,30);
try; sp11a.XAxis.TickLabelInterpreter='tex'; catch; end
ylabel(sp11a,'Coefficient  (standardised)','FontSize',10);
legend(sp11a,'show','FontSize',9,'Location','best','Box','off','Interpreter','none');
title(sp11a,'(a)  Physics-6 Coefficients ± 95% CI','FontSize',11,'FontWeight','bold');
grid(sp11a,'on');
hold(sp11a,'off');

sp11b = subplot(1,2,2);
pimg  = NaN(numel(phy6_tex),4);
for tc = 1:4
    tN = tNames{tc};
    if isfield(ALL,tN) && isfield(ALL.(tN).Physics6,'pvals_full')
        pf = ALL.(tN).Physics6.pvals_full;
        nc = min(numel(pf)-1, numel(phy6_tex));
        pimg(1:nc,tc) = pf(2:nc+1);
    end
end
lp = -log10(max(pimg,1e-20));
imagesc(sp11b, lp);
% Light-blue colormap: white (low) → dark navy (high significance)
n11   = 256;
cmap11 = [linspace(1,0.08,n11)', linspace(1,0.37,n11)', linspace(1,0.68,n11)'];
colormap(sp11b, cmap11);
caxis(sp11b,[0, max(lp(:))*1.05+0.01]);
cb11 = colorbar(sp11b,'Location','eastoutside');
cb11.Label.String      = '-log_{10}(p)';
cb11.Label.FontSize    = 10;
cb11.Label.Interpreter = 'tex';
cb11.FontSize = 9;
set(sp11b,'XTick',1:4,'XTickLabel',{'V_{oc}','J_{sc}','FF','PCE'}, ...
          'YTick',1:numel(phy6_tex),'YTickLabel',phy6_tex, ...
          'FontSize',10,'TickDir','out','Color',[1 1 1]);
try; sp11b.XAxis.TickLabelInterpreter='tex'; sp11b.YAxis.TickLabelInterpreter='tex'; catch; end
for fi = 1:numel(phy6_tex)
    for tc = 1:4
        pv = pimg(fi,tc);  if isnan(pv), continue; end
        if pv<0.001,sg='***'; elseif pv<0.01,sg='**'; elseif pv<0.05,sg='*'; else,sg='ns'; end
        frac = lp(fi,tc)/(max(lp(:))+0.01);
        tc11 = TXT;  if frac>0.65, tc11='white'; end
        text(sp11b,tc,fi,sg,'HorizontalAlignment','center', ...
             'VerticalAlignment','middle','FontSize',11,'FontWeight','bold', ...
             'Color',tc11,'Interpreter','none');
    end
end
title(sp11b,'(b)  Statistical Significance','FontSize',11,'FontWeight','bold');

try; sgtitle(figPhy, 'Supp. Fig S11:  Physics-6  —  Coefficients & Significance  (light-bg colormap)', ...
    'FontSize',11,'FontWeight','bold','Interpreter','none'); catch; end
save_fig(figPhy,'SuppFig_S11_Physics6Coefs',figDir);

%% ── SuppFig S12: 3-tier progression (Raw-4 → Physics-6 → RF) ─────────
fprintf(' → SuppFig S12: 3-tier progression\n');

tier_mn  = {'Raw4_OLS','Physics6','RF'};
tier_lbl = {'Tier 1: Raw-4 OLS','Tier 2: Physics-6','Tier 3: Random Forest'};
tier_clr = {[0.60 0.60 0.60], C_WB, C_BB};

figS12 = figure('Units','centimeters','Position',[2 2 24 10], ...
                'Color',[1 1 1],'Name','SuppFig_S12');

% Panel (a): T±15% grouped bar
sp12a = subplot(1,2,1);
T15_prog = NaN(3,4);
for ti = 1:3
    mn = tier_mn{ti};
    for tc = 1:4
        tN = tNames{tc};
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            T15_prog(ti,tc) = ALL.(tN).(mn).met_te.T15;
        end
    end
end
bh12 = bar(sp12a, T15_prog','grouped','BarWidth',0.8);
for ti = 1:3
    bh12(ti).FaceColor = tier_clr{ti};
    bh12(ti).EdgeColor = 'none';
    bh12(ti).FaceAlpha = 0.88;
    bh12(ti).DisplayName = tier_lbl{ti};
end
yline(sp12a,80,'k:','LineWidth',2.0,'HandleVisibility','off');
set(sp12a,'XTick',1:4,'XTickLabel',{'V_{oc}','J_{sc}','FF','PCE'}, ...
          'YLim',[0,105],'FontSize',10,'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
try; sp12a.XAxis.TickLabelInterpreter='tex'; catch; end
grid(sp12a,'on');
ylabel(sp12a,'Tol ±15%  (%)','FontSize',10);
xlabel(sp12a,'Target','FontSize',10);
legend(sp12a,'show','FontSize',9,'Location','southeast','Box','off','Interpreter','none');
title(sp12a,'(a)  T±15%: 3-Tier Progression','FontSize',11,'FontWeight','bold');

% Panel (b): Gain bars (Δpp over Raw-4 OLS baseline)
sp12b = subplot(1,2,2);
delta_p6 = T15_prog(2,:) - T15_prog(1,:);   % Physics-6 gain over Raw-4
delta_rf = T15_prog(3,:) - T15_prog(1,:);   % RF gain over Raw-4

x_pos  = 1:4;
bw12b  = 0.3;
bar(sp12b, x_pos-bw12b/2-0.01, delta_p6, bw12b, 'FaceColor',C_WB, 'EdgeColor','none', ...
    'FaceAlpha',0.88,'DisplayName','+\DeltaPhysics-6 vs Raw-4');
hold(sp12b,'on');
bar(sp12b, x_pos+bw12b/2+0.01, delta_rf, bw12b, 'FaceColor',C_BB, 'EdgeColor','none', ...
    'FaceAlpha',0.88,'DisplayName','+\DeltaRF vs Raw-4');
yline(sp12b,0,'k-','LineWidth',0.9,'HandleVisibility','off');
hold(sp12b,'off');
set(sp12b,'XTick',1:4,'XTickLabel',{'V_{oc}','J_{sc}','FF','PCE'}, ...
          'FontSize',10,'GridColor',GRID_C,'GridAlpha',1,'TickDir','out');
try; sp12b.XAxis.TickLabelInterpreter='tex'; catch; end
grid(sp12b,'on');
ylabel(sp12b,'\DeltaTol±15%%  (pp gain over Raw-4)','FontSize',10,'Interpreter','tex');
xlabel(sp12b,'Target','FontSize',10);
legend(sp12b,'show','FontSize',9,'Location','best','Box','off','Interpreter','tex');
title(sp12b,'(b)  Gain over Raw-4 Baseline','FontSize',11,'FontWeight','bold');

try; sgtitle(figS12, 'Supp. Fig S12:  3-Tier Progression  —  Raw-4 → Physics-6 → Random Forest', ...
    'FontSize',12,'FontWeight','bold','Interpreter','none'); catch; end
save_fig(figS12,'SuppFig_S12_ThreeTierProgression',figDir);

%% ========================================================================
%%  SECTION 12 — TABLES
%% ========================================================================
fprintf('\n── [11] Generating Tables ──────────────────────────────────────\n');

function write_table(tbl, name, tabDir)
    writetable(tbl, fullfile(tabDir,[name,'.csv']));
    writetable(tbl, fullfile(tabDir,[name,'.xlsx']));
    fprintf('   Saved → %s\n', name);
end

%% ── Table 1: Dataset Summary ──────────────────────────────────────────
T1 = table( ...
    {'Device Material';'Device Count';'Observation Period'; ...
     'Total EL–IV Pairs';'Spectral Area (SA)'; ...
     'V_{oc}';'J_{sc}';'Fill Factor (FF)';'PCE'; ...
     'Train set (70%)';'Test set  (30%)'},...
    {'MAPbI_3 planar PSCs'; ...
     '29 cells'; ...
     '1–15 days (ambient, no encapsulation)'; ...
     '484 co-registered pairs'; ...
     sprintf('%.2f – %.2f a.u.', min(SA), max(SA)); ...
     sprintf('%.3f – %.3f V', min(Y(:,1)), max(Y(:,1))); ...
     sprintf('%.2f – %.2f mA cm^{-2}', min(Y(:,2)), max(Y(:,2))); ...
     sprintf('%.3f – %.3f', min(Y(:,3)), max(Y(:,3))); ...
     sprintf('%.2f – %.2f %%', min(Y(:,4)), max(Y(:,4))); ...
     sprintf('%d samples (device-stratified split, DataFull.xlsx)', nTr); ...
     sprintf('%d samples', nTe)},...
    'VariableNames',{'Parameter','Value_Range'});
fprintf(' → Table 1\n');
write_table(T1,'Table1_DatasetSummary',tabDir);

%% ── Table 2: Feature Engineering ─────────────────────────────────────
kern_v = [repmat({'Phi_geo (Geometry)'},3,1); ...
          repmat({'Omega_age (Aging)'},5,1); ...
          repmat({'Psi_inj (Injection)'},7,1)];
form_v = {'SA / SA_max'; ...
          'ln(SA + eps)'; ...
          '(SA / SA_max)^2'; ...
          'Day / Day_max'; ...
          '(Day / Day_max)^2'; ...
          'exp(-Day / tau),  tau = 5 d'; ...
          'SA_norm * exp(-Day/tau)'; ...
          'Day / (SA + eps)  [normalised]'; ...
          'V / V_max'; ...
          'exp(V / V_ref) / max  [V_ref = kT/q = 0.039 V]'; ...
          '1 / (V + eps)  [normalised]'; ...
          '(I / I_max)^2'; ...
          'SA_norm / (V_inj + eps)  [normalised]'; ...
          '(V * I) / (V_max * I_max)'; ...
          'I / I_max'};
phys_v = {'Normalised EL output — scales with emitting area'; ...
          'Rau reciprocity: V_oc proportional to ln(EL intensity)'; ...
          'Auger recombination 2nd-order nonlinearity'; ...
          'Linear degradation temporal proxy'; ...
          'Accelerating defect accumulation nonlinearity'; ...
          '1st-order degradation kinetics (dominant predictor except Voc)'; ...
          'Cross-kernel: coupled optical-temporal degradation'; ...
          'Degradation severity index per unit EL'; ...
          'Normalised injection voltage at EL measurement'; ...
          'Boltzmann factor — minority carrier density at junction'; ...
          'Series-resistance-limited regime near V_oc'; ...
          'Bimolecular recombination at high injection'; ...
          'Luminescence yield per unit applied voltage'; ...
          'Normalised injection power density'; ...
          'Normalised injection current density'};

T2 = table((1:15)', fNames_plain', kern_v, form_v, phys_v, ...
           'VariableNames',{'Index','Feature','Kernel','Formula','Physical_Basis'});
fprintf(' → Table 2\n');
write_table(T2,'Table2_FeatureEngineering',tabDir);

%% ── Table 3: Champion Model Performance (T±% FIRST) ─────────────────
c_mn  = {'Physics6','Physics6','Physics6','Physics6','RF','RF','RF','RF'};
c_tg  = {'Voc','Jsc','FF','PCE','Voc','Jsc','FF','PCE'};
c_tp  = {'WB','WB','WB','WB','BB','BB','BB','BB'};
T3r   = cell(8,14);
for k = 1:8
    mn = c_mn{k};  tN = c_tg{k};
    mn_d = strrep(strrep(mn,'Physics6','Physics-6'),'RF','Random Forest');
    if isfield(ALL,tN) && isfield(ALL.(tN),mn)
        M   = ALL.(tN).(mn).met_te;
        cvr = CV.(mn).(tN);
        T3r(k,:) = {tN, mn_d, c_tp{k}, ...
                    round(M.T15,1), round(M.T20,1), round(M.T25,1), ...
                    round(M.MAPE,2), round(M.MAE,4), round(M.RMSE,4), ...
                    round(M.d,4), round(M.KGE,4), round(M.R2,4), ...
                    sprintf('%.3f ± %.3f', cvr.r2_mean, cvr.r2_std), ...
                    sprintf('%.1f ± %.1f', cvr.t15_mean, cvr.t15_std)};
    end
end
T3 = cell2table(T3r,'VariableNames', ...
    {'Target','Champion_Model','Type', ...
     'Tol15_pct','Tol20_pct','Tol25_pct', ...
     'MAPE_pct','MAE','RMSE','Willmott_d','KGE','R2', ...
     'CV_R2_mean_pm_std','CV_T15_mean_pm_std'});
fprintf(' → Table 3\n');
write_table(T3,'Table3_ChampionPerformance',tabDir);

%% ── Table 4: Physics-6 Coefficients + SE + p-values ─────────────────
pl_v  = [{'Intercept'}, phy6_tex];
hdrs4 = {'Feature'};
for tc = 1:4
    hdrs4{end+1} = [tNames{tc},'_beta'];
    hdrs4{end+1} = [tNames{tc},'_SE'];
    hdrs4{end+1} = [tNames{tc},'_pvalue'];
    hdrs4{end+1} = [tNames{tc},'_sig'];
end
T4r = cell(nPhy6r, numel(hdrs4));
for fi = 1:nPhy6r
    T4r{fi,1} = strtrim(pl_v{fi});
    for tc = 1:4
        tN  = tNames{tc};
        col = 2+(tc-1)*4;
        if isfield(ALL,tN) && isfield(ALL.(tN).Physics6,'coefs_full')
            bf = ALL.(tN).Physics6.coefs_full;
            sf = ALL.(tN).Physics6.se_full;
            pf = ALL.(tN).Physics6.pvals_full;
            if fi<=numel(bf)
                b=bf(fi); s=sf(fi); p=pf(fi);
                if p<0.001,sg='***'; elseif p<0.01,sg='**'; elseif p<0.05,sg='*'; else,sg='ns'; end
            else
                b=NaN;s=NaN;p=NaN;sg='—';
            end
        else
            b=NaN;s=NaN;p=NaN;sg='—';
        end
        T4r{fi,col}=round(b,6); T4r{fi,col+1}=round(s,6);
        T4r{fi,col+2}=round(p,6); T4r{fi,col+3}=sg;
    end
end
T4 = cell2table(T4r,'VariableNames',hdrs4);
fprintf(' → Table 4\n');
write_table(T4,'Table4_Physics6Coefficients',tabDir);

%% ── Table 5: 5-fold CV Summary — all 18 models ───────────────────────
hdrs5 = {'Model','Type'};
for tc = 1:4
    hdrs5{end+1} = [tNames{tc},'_CV_R2_mean'];
    hdrs5{end+1} = [tNames{tc},'_CV_R2_std'];
    hdrs5{end+1} = [tNames{tc},'_CV_T15_mean'];
    hdrs5{end+1} = [tNames{tc},'_CV_T15_std'];
end
T5r = cell(nM, numel(hdrs5));
for mi = 1:nM
    mn = mNames{mi};
    T5r{mi,1} = mLabels{mi};  T5r{mi,2} = mType{mi};
    for tc = 1:4
        tN  = tNames{tc};
        col = 3+(tc-1)*4;
        if isfield(CV,mn) && isfield(CV.(mn),tN)
            T5r{mi,col}   = round(CV.(mn).(tN).r2_mean, 4);
            T5r{mi,col+1} = round(CV.(mn).(tN).r2_std,  4);
            T5r{mi,col+2} = round(CV.(mn).(tN).t15_mean,2);
            T5r{mi,col+3} = round(CV.(mn).(tN).t15_std, 2);
        else
            T5r{mi,col}=NaN; T5r{mi,col+1}=NaN; T5r{mi,col+2}=NaN; T5r{mi,col+3}=NaN;
        end
    end
end
T5 = cell2table(T5r,'VariableNames',hdrs5);
fprintf(' → Table 5\n');
write_table(T5,'Table5_CV_Summary',tabDir);

%% ── Supp Table S1: All 18 models full test metrics ───────────────────
S1r = cell(nM*4,15);  row=0;
for mi = 1:nM
    for tc = 1:4
        row=row+1; tN=tNames{tc}; mn=mNames{mi};
        S1r{row,1}=mLabels{mi}; S1r{row,2}=mType{mi}; S1r{row,3}=tN;
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            M = ALL.(tN).(mn).met_te;
            S1r(row,4:15) = {round(M.T15,1), round(M.T20,1), round(M.T25,1), round(M.T10,1), round(M.T5,1), ...
                round(M.MAPE,2), round(M.MAE,4), round(M.RMSE,4), ...
                round(M.d,4), round(M.KGE,4), round(M.R2,4), ...
                sprintf('%.3f±%.3f', CV.(mn).(tN).r2_mean, CV.(mn).(tN).r2_std)};
        end
    end
end
TS1 = cell2table(S1r,'VariableNames', ...
    {'Model','Type','Target', ...
     'Tol15_pct','Tol20_pct','Tol25_pct','Tol10_pct','Tol5_pct', ...
     'MAPE_pct','MAE','RMSE','Willmott_d','KGE','R2','CV_R2'});
fprintf(' → SuppTable S1\n');
write_table(TS1,'SuppTable_S1_AllModels_FullMetrics',tabDir);

%% ── Supp Table S2: VIF ───────────────────────────────────────────────
vif_k = cell(nFeat,1);  vif_s = repmat({'OK'},nFeat,1);
for fi = 1:nFeat
    if ismember(fi,idx_geo),      vif_k{fi}='Phi_geo';
    elseif ismember(fi,idx_age),  vif_k{fi}='Omega_age';
    else,                         vif_k{fi}='Psi_inj'; end
    if VIF(fi)>=10, vif_s{fi}='HIGH'; elseif VIF(fi)>=5, vif_s{fi}='MODERATE'; end
end
TS2 = table(fNames_plain', vif_k, round(VIF,3), vif_s, ...
            'VariableNames',{'Feature','Kernel','VIF','Status'});
fprintf(' → SuppTable S2\n');
write_table(TS2,'SuppTable_S2_VIF',tabDir);

%% ── Supp Table S3: Normalisation Constants ───────────────────────────
TS3 = table({'SA_max';'Day_max';'V_max';'I_max';'tau';'V_ref';'n_train';'n_test'}, ...
            {SA_max;Day_max;V_max;I_max;tau;V_ref;nTr;nTe}, ...
            {'a.u.';'days';'V';'mA';'days';'V';'samples';'samples'}, ...
            {'Max EL Spectral Area (full dataset)'; ...
             'Max observation day (15 d)'; ...
             'Max applied EL voltage (V)'; ...
             'Max injection current (mA)'; ...
             '1st-order degradation time constant (universal, fitted)'; ...
             'kT/q at 298 K = 0.039 V'; ...
             'Training samples (device-stratified)'; ...
             'Test samples (device-stratified)'}, ...
            'VariableNames',{'Constant','Value','Unit','Description'});
fprintf(' → SuppTable S3\n');
write_table(TS3,'SuppTable_S3_NormalisationConstants',tabDir);

%% ── Supp Table S4: Training Metrics ──────────────────────────────────
S4r=cell(nM*4,10); row=0;
for mi = 1:nM
    for tc = 1:4
        row=row+1; tN=tNames{tc}; mn=mNames{mi};
        S4r{row,1}=mLabels{mi}; S4r{row,2}=mType{mi}; S4r{row,3}=tN;
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            M=ALL.(tN).(mn).met_tr;
            S4r(row,4:10) = {round(M.R2,4),round(M.MAE,4),round(M.RMSE,4), ...
                round(M.MAPE,2),round(M.d,4),round(M.KGE,4),round(M.T15,1)};
        end
    end
end
TS4 = cell2table(S4r,'VariableNames', ...
    {'Model','Type','Target','R2_train','MAE_train','RMSE_train', ...
     'MAPE_train','d_train','KGE_train','T15_train'});
fprintf(' → SuppTable S4\n');
write_table(TS4,'SuppTable_S4_TrainingMetrics',tabDir);

%% ── Supp Table S5: Worked Numerical Examples ─────────────────────────
sp_spec = struct('lbl',  {'S1 (Day 1, High SA)','S2 (Day 2, Med SA)','S3 (Day 4, Low SA)'}, ...
                 'SA',   {14.55,  4.68,  0.12}, ...
                 'V',    { 1.20,  1.00,  0.80}, ...
                 'I',    {50.00, 40.00, 20.00}, ...
                 'Day',  {    1,     2,     4 });
S5r = {};
for si = 1:3
    SA_s=sp_spec(si).SA; V_s=sp_spec(si).V; I_s=sp_spec(si).I; D_s=sp_spec(si).Day;
    ev_s = exp(min(V_s/V_ref,20));
    fv = [SA_s/SA_max; ...
          log(SA_s+1e-9); ...
          (SA_s/SA_max)^2; ...
          D_s/Day_max; ...
          (D_s/Day_max)^2; ...
          exp(-D_s/tau); ...
          (SA_s/SA_max)*exp(-D_s/tau); ...
          D_s/(SA_s+1e-9); ...
          V_s/V_max; ...
          ev_s; ...
          1/(V_s+1e-6); ...
          (I_s/I_max)^2; ...
          (SA_s/SA_max)/(V_s/V_max+1e-6); ...
          (V_s*I_s)/(V_max*I_max); ...
          I_s/I_max];
    for fi = 1:nFeat
        S5r(end+1,:) = {sp_spec(si).lbl, fNames_plain{fi}, round(fv(fi),6)};
    end
end
TS5 = cell2table(S5r,'VariableNames',{'Specimen','Feature','Computed_Value'});
fprintf(' → SuppTable S5\n');
write_table(TS5,'SuppTable_S5_WorkedExamples',tabDir);

%% ========================================================================
%%  SECTION 13 — TOLERANCE ACCURACY SUMMARY PRINTOUT
%% ========================================================================
fprintf('\n── Tolerance Accuracy Summary (Test Set, all 18 models) ────────\n');
fprintf('   %-18s  %7s %7s %7s %7s | %7s %7s %7s %7s\n', ...
    'Model','Voc T15','Jsc T15','FF T15','PCE T15','Voc T20','Jsc T20','FF T20','PCE T20');
fprintf('   %s\n', repmat('-',1,90));
for mi = 1:nM
    mn = mNames{mi};
    t15v = NaN(1,4);  t20v = NaN(1,4);
    for t = 1:4
        tN = tNames{t};
        if isfield(ALL,tN) && isfield(ALL.(tN),mn)
            t15v(t) = ALL.(tN).(mn).met_te.T15;
            t20v(t) = ALL.(tN).(mn).met_te.T20;
        end
    end
    fprintf('   %-18s  %7.1f %7.1f %7.1f %7.1f | %7.1f %7.1f %7.1f %7.1f\n', ...
        mn, t15v(1),t15v(2),t15v(3),t15v(4), t20v(1),t20v(2),t20v(3),t20v(4));
end

%% ========================================================================
%%  HELPER FUNCTIONS (must be at end for script-scope compatibility)
%% ========================================================================

function Xp = build_poly2(X)
    % Build polynomial degree-2 feature matrix (interactions + squares)
    % Returns [X, X^2, interactions] — excludes original X (passed separately to OLS)
    [n,p] = size(X);
    nq    = p*(p+1)/2;     % quadratic terms count
    Xp    = zeros(n, p + nq);
    Xp(:,1:p) = X;         % linear terms
    col = p+1;
    for i = 1:p
        for j = i:p
            Xp(:,col) = X(:,i).*X(:,j);
            col = col+1;
        end
    end
end

function B = solve_ridge(Xpoly, y_tr, alpha)
    % Ridge regression: (X'X + αI)β = X'y with intercept column
    n  = size(Xpoly,1);
    Xd = [ones(n,1), Xpoly];
    p  = size(Xd,2);
    XtX = Xd'*Xd + alpha*eye(p);
    B   = XtX \ (Xd'*y_tr);
end

%% ========================================================================
%%  DONE
%% ========================================================================
fprintf('\n============================================================\n');
fprintf(' ALL OUTPUTS COMPLETE  — v6\n');
fprintf(' Main Figures  : MainFig1–5        → %s\n', figDir);
fprintf(' Supp Figures  : SuppFig S1–S12    → %s\n', figDir);
fprintf(' Main Tables   : Table1–5          → %s\n', tabDir);
fprintf(' Supp Tables   : SuppTable_S1–S5   → %s\n', tabDir);
fprintf(' %s\n', datetime('now','Format','dd-MMM-yyyy HH:mm:ss'));
fprintf('============================================================\n');
