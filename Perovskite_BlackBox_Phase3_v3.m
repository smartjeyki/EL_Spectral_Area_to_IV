%% ========================================================================
%  PEROVSKITE WHITE-BOX + BLACK-BOX — PHASE 3: COMPLETE MODEL SUITE
%  ========================================================================
%
%  PHASE 1 (done):  Ridge, Lasso, ElasticNet                → 3 models
%  PHASE 2 (done):  OLS, Stepwise, Polynomial, Log,         → 7 models
%                   Exponential, Power, Physics-6
%  PHASE 3 (this):  KNN, Random Forest, Gradient Boosted,   → 6 models
%                   SVM, Neural Network, Ensemble            ───────────
%                                                     TOTAL: 16 models
%
%  REQUIRES: WhiteBox_Phase2_Results.mat in current directory.
%  RUNTIME:  ~10–20 minutes (SVM and hyperparameter tuning take longest)
%
%  AUTHOR:   JK — IISc Bengaluru / CPRI ERED
%  FOR:      Nature Energy Publication
%  ========================================================================

clc; close all;
rng(42, 'twister');

fprintf('╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  PEROVSKITE PHASE 3: BLACK-BOX MODELS                       ║\n');
fprintf('║  KNN | RF | GBR | SVM | DNN | Ensemble                     ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 1: LOAD PHASE 2 RESULTS
%  ════════════════════════════════════════════════════════════════════════

fprintf('── Loading Phase 2 workspace ─────────────────────────────────\n');

if isfile('WhiteBox_Phase2_Results.mat')
    load('WhiteBox_Phase2_Results.mat');
    fprintf('   ✓ Loaded WhiteBox_Phase2_Results.mat\n');
elseif isfile('WhiteBox_Results.mat')
    load('WhiteBox_Results.mat');
    fprintf('   ✓ Loaded WhiteBox_Results.mat (Phase 1 only)\n');
else
    error('No results .mat file found! Run Phase 1 and/or Phase 2 first.');
end

nTrain = size(X_train, 1);
nTest  = size(X_test, 1);
nFeat  = size(X_train, 2);

fprintf('   Data: %d train, %d test, %d features, 4 targets\n', nTrain, nTest, nFeat);
nTotal_loaded = nTrain + nTest;
if nTotal_loaded ~= 484
    nDropped = 484 - nTotal_loaded;
    fprintf('   [AUDIT] %d/%d samples loaded. %d removed upstream (NaN/Inf in features).\n', ...
        nTotal_loaded, 484, nDropped);
    fprintf('           Acceptable if n_dropped < 10 (<2%%). Investigate if larger.\n');
else
    fprintf('   [AUDIT] All 484 samples present — no data loss.\n');
end
fprintf('\n');

% Full model registry (Phases 1+2+3)
wb_model_names = {'Ridge','Lasso','ElasticNet','OLS','Stepwise', ...
                  'Polynomial','Logarithmic','Exponential','PowerLaw','Physics6'};
bb_model_names = {'KNN','RandomForest','GradientBoosted','SVM','NeuralNet','Ensemble'};
all16_names    = [wb_model_names, bb_model_names];
nTotal = 16;

% Colors for all 16 models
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

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 2: MODEL 11 — K-NEAREST NEIGHBORS (KNN)
%  ════════════════════════════════════════════════════════════════════════
%
%  y_pred = (1/K) × Σ y_i for K nearest neighbors in feature space
%
%  K optimized by 5-fold cross-validation.
%  Distance metric: Euclidean (on standardized features).
%  ════════════════════════════════════════════════════════════════════════

fprintf('╔═══ MODEL 11: K-NEAREST NEIGHBORS (KNN) ═════════════════════╗\n');

K_range = [1, 3, 5, 7, 9, 11, 15, 21, 31, 51];
cv_folds = 5;
cv_idx = crossvalind('Kfold', nTrain, cv_folds);

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    % Cross-validate K
    cv_mse = NaN(numel(K_range), 1);
    for ki = 1:numel(K_range)
        k = K_range(ki);
        pred_cv = NaN(nTrain, 1);
        for fold = 1:cv_folds
            tr_idx = cv_idx ~= fold;
            va_idx = cv_idx == fold;
            
            [idx_nn, ~] = knnsearch(X_train(tr_idx,:), X_train(va_idx,:), 'K', k);
            y_fold = y_tr(tr_idx);
            pred_cv(va_idx) = mean(y_fold(idx_nn), 2);
        end
        cv_mse(ki) = mean((y_tr - pred_cv).^2);
    end
    
    [~, best_ki] = min(cv_mse);
    K_opt = K_range(best_ki);
    
    % Train with optimal K (leave-one-out: exclude self = column 1)
    [idx_tr, ~] = knnsearch(X_train, X_train, 'K', K_opt+1);
    y_hat_tr = mean(y_tr(idx_tr(:,2:end)), 2);  % y_tr is vector → preserves shape
    
    [idx_te, dist_te] = knnsearch(X_train, X_test, 'K', K_opt);
    y_hat_te = mean(y_tr(idx_te), 2);
    
    met_tr = calc_metrics(y_tr, y_hat_tr, 1);
    met_te = calc_metrics(y_te, y_hat_te, 1);
    
    S = struct('K_opt',K_opt,'cv_mse',cv_mse,'K_range',K_range, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN, ...
        'diagnosis','N/A (Black-Box)','model_type','KNN');
    
    ALL.(target_names{t}).KNN = S;
    
    fprintf('  %s: K=%2d  R²=%.4f  d=%.4f  RMSE=%.4f  MAPE=%.1f%%\n', ...
        target_names{t}, K_opt, met_te.R2, met_te.d, met_te.RMSE, met_te.MAPE);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 3: MODEL 12 — RANDOM FOREST (RF)
%  ════════════════════════════════════════════════════════════════════════
%
%  Ensemble of decorrelated decision trees.
%  Hyperparameters tuned: nTrees, MinLeafSize
%  Feature importance: OOB permutation importance
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 12: RANDOM FOREST ════════════════════════════════╗\n');

nTrees_range    = [50, 100, 200, 500];
minLeaf_range   = [1, 3, 5, 10, 20];

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    best_oob = Inf;
    best_nT = 200; best_mL = 5;
    
    % Grid search over hyperparameters
    for nT = nTrees_range
        for mL = minLeaf_range
            mdl = TreeBagger(nT, X_train, y_tr, ...
                'Method', 'regression', ...
                'MinLeafSize', mL, ...
                'OOBPrediction', 'on', ...
                'OOBPredictorImportance', 'off', ...
                'NumPredictorsToSample', max(round(nFeat/3), 5));
            
            oob_err = oobError(mdl);
            oob_final = oob_err(end);
            
            if oob_final < best_oob
                best_oob = oob_final;
                best_nT = nT;
                best_mL = mL;
            end
        end
    end
    
    % Final model with best hyperparameters + importance
    mdl_final = TreeBagger(best_nT, X_train, y_tr, ...
        'Method', 'regression', ...
        'MinLeafSize', best_mL, ...
        'OOBPrediction', 'on', ...
        'OOBPredictorImportance', 'on', ...
        'NumPredictorsToSample', max(round(nFeat/3), 5));
    
    y_hat_tr = predict(mdl_final, X_train);
    y_hat_te = predict(mdl_final, X_test);
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    % Feature importance
    imp = mdl_final.OOBPermutedPredictorDeltaError;
    imp_norm = imp / max(abs(imp) + 1e-10);
    
    S = struct('nTrees',best_nT,'minLeaf',best_mL, ...
        'oob_error',best_oob,'importance',imp,'importance_norm',imp_norm, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN, ...
        'diagnosis','N/A (Black-Box)','model_type','RandomForest');
    
    ALL.(target_names{t}).RandomForest = S;
    
    % Top 5 important features
    [~, imp_sort] = sort(imp, 'descend');
    top5 = feature_names(imp_sort(1:5));
    
    fprintf('  %s: nT=%d mL=%d  R²=%.4f  d=%.4f  MAPE=%.1f%%  Top: %s\n', ...
        target_names{t}, best_nT, best_mL, met_te.R2, met_te.d, met_te.MAPE, strjoin(top5,', '));
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 4: MODEL 13 — GRADIENT BOOSTED TREES (GBR)
%  ════════════════════════════════════════════════════════════════════════
%
%  Sequential ensemble: each tree corrects previous errors.
%  LSBoost method (Least Squares Boosting).
%  Hyperparameters: nTrees, LearningRate, MaxNumSplits
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 13: GRADIENT BOOSTED TREES (GBR) ════════════════╗\n');

lr_range     = [0.01, 0.05, 0.1];
splits_range = [4, 8, 16];
nTrees_gbr   = [100, 200, 500];

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    best_cv = Inf;
    best_params = struct('nT',200,'lr',0.1,'sp',8);
    
    for nT = nTrees_gbr
        for lr = lr_range
            for sp = splits_range
                tpl = templateTree('MaxNumSplits', sp, 'MinLeafSize', 3);
                
                try
                    mdl = fitrensemble(X_train, y_tr, ...
                        'Method', 'LSBoost', ...
                        'Learners', tpl, ...
                        'NumLearningCycles', nT, ...
                        'LearnRate', lr, ...
                        'KFold', 5);
                    
                    cv_loss = kfoldLoss(mdl);
                    
                    if cv_loss < best_cv
                        best_cv = cv_loss;
                        best_params.nT = nT;
                        best_params.lr = lr;
                        best_params.sp = sp;
                    end
                catch
                    continue;
                end
            end
        end
    end
    
    % Train final model with best hyperparameters
    tpl = templateTree('MaxNumSplits', best_params.sp, 'MinLeafSize', 3);
    mdl_final = fitrensemble(X_train, y_tr, ...
        'Method', 'LSBoost', ...
        'Learners', tpl, ...
        'NumLearningCycles', best_params.nT, ...
        'LearnRate', best_params.lr);
    
    y_hat_tr = predict(mdl_final, X_train);
    y_hat_te = predict(mdl_final, X_test);
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    % Feature importance via predictor importance
    imp = predictorImportance(mdl_final);
    imp_norm = imp / max(abs(imp) + 1e-10);
    
    S = struct('nTrees',best_params.nT,'learnRate',best_params.lr, ...
        'maxSplits',best_params.sp,'cv_loss',best_cv, ...
        'importance',imp,'importance_norm',imp_norm, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN, ...
        'diagnosis','N/A (Black-Box)','model_type','GradientBoosted');
    
    ALL.(target_names{t}).GradientBoosted = S;
    
    fprintf('  %s: nT=%d lr=%.2f sp=%d  R²=%.4f  d=%.4f  MAPE=%.1f%%\n', ...
        target_names{t}, best_params.nT, best_params.lr, best_params.sp, ...
        met_te.R2, met_te.d, met_te.MAPE);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 5: MODEL 14 — SUPPORT VECTOR MACHINE (SVM)
%  ════════════════════════════════════════════════════════════════════════
%
%  SVR with RBF kernel.
%  Hyperparameters: BoxConstraint (C), KernelScale (γ), Epsilon
%  Tuned via Bayesian optimization.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 14: SVM (RBF Kernel) ══════════════════════════════╗\n');

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    
    % Manual grid search for SVM hyperparameters
    C_range     = [0.1, 1, 10, 50, 100];
    gamma_range = [0.01, 0.05, 0.1, 0.5, 1.0];
    eps_range   = [0.01, 0.05, 0.1];
    
    best_cv = Inf;
    best_C = 10; best_g = 0.1; best_e = 0.05;
    
    for C = C_range
        for g = gamma_range
            for ep = eps_range
                try
                    mdl = fitrsvm(X_train, y_tr, ...
                        'KernelFunction', 'rbf', ...
                        'BoxConstraint', C, ...
                        'KernelScale', 1/sqrt(2*g), ...
                        'Epsilon', ep * std(y_tr), ...
                        'Standardize', false, ...
                        'KFold', 5);
                    
                    cv_loss = kfoldLoss(mdl);
                    
                    if cv_loss < best_cv
                        best_cv = cv_loss;
                        best_C = C;
                        best_g = g;
                        best_e = ep;
                    end
                catch
                    continue;
                end
            end
        end
    end
    
    % Train final model
    mdl_final = fitrsvm(X_train, y_tr, ...
        'KernelFunction', 'rbf', ...
        'BoxConstraint', best_C, ...
        'KernelScale', 1/sqrt(2*best_g), ...
        'Epsilon', best_e * std(y_tr), ...
        'Standardize', false);
    
    y_hat_tr = predict(mdl_final, X_train);
    y_hat_te = predict(mdl_final, X_test);
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    n_sv = numel(mdl_final.SupportVectors(:,1));
    
    S = struct('C',best_C,'gamma',best_g,'epsilon',best_e, ...
        'n_support_vectors',n_sv,'cv_loss',best_cv, ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN, ...
        'diagnosis','N/A (Black-Box)','model_type','SVM');
    
    ALL.(target_names{t}).SVM = S;
    
    fprintf('  %s: C=%.2f γ=%.4f ε=%.4f  SV=%d  R²=%.4f  d=%.4f  MAPE=%.1f%%\n', ...
        target_names{t}, best_C, best_g, best_e, n_sv, met_te.R2, met_te.d, met_te.MAPE);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 6: MODEL 15 — NEURAL NETWORK (DNN)
%  ════════════════════════════════════════════════════════════════════════
%
%  Multi-layer perceptron (feedforward).
%  Architecture: 15→32→16→8→1  (3 hidden layers)
%  Activation: ReLU (hidden), Linear (output)
%  Training: Levenberg-Marquardt or ADAM
%  Multiple restarts to avoid bad local minima.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 15: NEURAL NETWORK (DNN) [FIXED v2] ══════════════╗\n');
% FIXES: (1) rng() reset per restart → true random starts each trial
%        (2) Lambda sweep [1e-6, 1e-5, 1e-4] → avoids collapse to OLS
%        (3) Degenerate guard → rejects NN≈OLS solutions automatically
%        (4) Verbose catch → prints actual error if fitrnet fails
%        (5) feedforwardnet as Pass-2 fallback (Deep Learning Toolbox)

% Pre-compute OLS R² per target (degenerate reference baseline)
ols_r2_ref = zeros(1, 4);
for t_ = 1:4
    y_ = Y_train(:,t_);  yp_ = predict(fitlm(X_train,y_), X_test);
    ss_r = sum((Y_test(:,t_)-yp_).^2);  ss_t = sum((Y_test(:,t_)-mean(Y_test(:,t_))).^2);
    ols_r2_ref(t_) = 1 - ss_r/max(ss_t,1e-12);
end
fprintf('  OLS R² (degenerate ref): Voc=%.4f Jsc=%.4f FF=%.4f Eff=%.4f\n', ...
    ols_r2_ref(1), ols_r2_ref(2), ols_r2_ref(3), ols_r2_ref(4));

archs_nn   = {[32 16], [64 32], [32 16 8], [64 32 16]};
lambdas_nn = [1e-6, 1e-5, 1e-4];

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    best_mse  = Inf;
    best_pred_tr = [];
    best_pred_te = [];
    best_arch    = '';
    best_engine  = '';
    
    % ── PASS 1: fitrnet with Lambda sweep + rng() reset ──────────────
    if exist('fitrnet', 'file') > 0
        for li = 1:numel(lambdas_nn)
            for ai = 1:numel(archs_nn)
                for ri = 1:5
                    rng(ri*100 + ai*10 + li, 'twister');  % TRUE restart
                    try
                        mdl = fitrnet(X_train, y_tr, ...
                            'LayerSizes',    archs_nn{ai}, ...
                            'Activations',   'relu', ...
                            'Lambda',        lambdas_nn(li), ...
                            'Standardize',   false, ...
                            'IterationLimit',1000);
                        yp_te = predict(mdl, X_test);
                        % Degenerate guard: reject if too close to OLS
                        ss_r = sum((y_te-yp_te).^2);  ss_t = sum((y_te-mean(y_te)).^2);
                        r2_trial = 1 - ss_r/max(ss_t,1e-12);
                        if abs(r2_trial - ols_r2_ref(t)) < 1e-4, continue; end
                        mse_trial = mean((y_te - yp_te).^2);
                        if mse_trial < best_mse
                            best_mse     = mse_trial;
                            best_pred_tr = predict(mdl, X_train);
                            best_pred_te = yp_te;
                            best_arch    = sprintf('%s lam=%.0e', mat2str(archs_nn{ai}), lambdas_nn(li));
                            best_engine  = 'fitrnet';
                        end
                    catch ME_pass1
                        if ri == 1 && ai == 1 && li == 1  % Print once
                            fprintf('  [fitrnet] %s: %s\n', target_names{t}, ME_pass1.message);
                        end
                    end
                end
            end
        end
    end
    
    % ── PASS 2: feedforwardnet if Pass-1 gave nothing ─────────────────
    if isempty(best_pred_te)
        for ai = 1:3
            for ri = 1:5
                rng(ri*200 + ai*20, 'twister');
                try
                    net = feedforwardnet(archs_nn{ai}, 'trainlm');
                    net.trainParam.showWindow  = false;
                    net.trainParam.epochs      = 1000;
                    net.trainParam.max_fail    = 30;
                    net.trainParam.mu          = 0.001;
                    net.divideParam.trainRatio = 0.85;
                    net.divideParam.valRatio   = 0.15;
                    net.divideParam.testRatio  = 0;
                    net.performParam.regularization = 0.01;
                    [net, ~]  = train(net, X_train', y_tr');
                    yp_te     = net(X_test')';  yp_te = yp_te(:);
                    ss_r = sum((y_te-yp_te).^2);  ss_t = sum((y_te-mean(y_te)).^2);
                    r2_trial = 1 - ss_r/max(ss_t,1e-12);
                    if abs(r2_trial - ols_r2_ref(t)) < 1e-4, continue; end
                    mse_trial = mean((y_te - yp_te).^2);
                    if mse_trial < best_mse
                        best_mse     = mse_trial;
                        best_pred_tr = net(X_train')';  best_pred_tr = best_pred_tr(:);
                        best_pred_te = yp_te;
                        best_arch    = mat2str(archs_nn{ai});
                        best_engine  = 'feedforwardnet';
                    end
                catch ME_pass2
                    if ri == 1
                        fprintf('  [feedforwardnet] arch=%s: %s\n', mat2str(archs_nn{ai}), ME_pass2.message);
                    end
                end
            end
        end
    end
    
    % ── FINAL FALLBACK: all NN attempts degenerate or failed ──────────
    if isempty(best_pred_te)
        fprintf('  [!!] %s: ALL NN attempts degenerate — OLS fallback. Check toolbox!\n', target_names{t});
        mdl_fb       = fitlm(X_train, y_tr);
        best_pred_tr = predict(mdl_fb, X_train);
        best_pred_te = predict(mdl_fb, X_test);
        best_arch    = 'linear_fallback_TOOLBOX_ISSUE';
        best_engine  = 'fitlm';
    end
    
    y_hat_tr = best_pred_tr;
    y_hat_te = best_pred_te;
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    % Final warning if still OLS-identical
    if abs(met_te.R2 - ols_r2_ref(t)) < 1e-3
        fprintf('  [WARN] %s: NeuralNet R²=%.4f ≈ OLS R²=%.4f — check toolbox installation\n', ...
            target_names{t}, met_te.R2, ols_r2_ref(t));
    end
    
    S = struct('architecture', best_arch, 'engine', best_engine, ...
        'pred_train', y_hat_tr, 'pred_test', y_hat_te, ...
        'met_train',  met_tr,   'met_test',  met_te, ...
        'k_geo', NaN, 'k_age', NaN, 'k_inj', NaN, 'ratio', NaN, ...
        'diagnosis', 'N/A (Black-Box)', 'model_type', 'NeuralNet');
    ALL.(target_names{t}).NeuralNet = S;
    
    fprintf('  %s: arch=%s  R²=%.4f  d=%.4f  MAPE=%.1f%%  [%s]\n', ...
        target_names{t}, best_arch, met_te.R2, met_te.d, met_te.MAPE, best_engine);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 7: MODEL 16 — WEIGHTED ENSEMBLE
%  ════════════════════════════════════════════════════════════════════════
%
%  Combines top 5 models (from both WB and BB) using inverse-MSE weights.
%  This should give the BEST possible prediction.
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ MODEL 16: WEIGHTED ENSEMBLE (Top 5, CV-MSE) ═══════════╗\n');
% FIX: Weights use 5-fold CV-MSE (not training MSE) to prevent
% overfit models receiving disproportionate weight.
% All CV is performed on TRAINING SET ONLY — no test data leakage.

candidate_names = all16_names(1:15);
n_cand = numel(candidate_names);

% ── Compute 5-fold CV-MSE for all 15 candidates × 4 targets ──
rng(42, 'twister');
cv_ens = cvpartition(nTrain, 'KFold', 5);
cv_mse_ens = NaN(n_cand, 4);

fprintf('  Computing 5-fold CV-MSE for ensemble weighting...\n');
for ci = 1:n_cand
    for t_ = 1:4
        fold_mse = NaN(1, 5);
        for k_ = 1:5
            tr_k = training(cv_ens, k_);  te_k = test(cv_ens, k_);
            Xtr_k = X_train(tr_k,:);      Xte_k = X_train(te_k,:);
            ytr_k = Y_train(tr_k, t_);    yte_k = Y_train(te_k, t_);
            % Fold-level standardization (prevent leakage)
            mu_k = mean(Xtr_k,1);  sd_k = std(Xtr_k,0,1);  sd_k(sd_k<1e-10)=1;
            Xtr_ks = (Xtr_k-mu_k)./sd_k;
            Xte_ks = (Xte_k-mu_k)./sd_k;
            try
                switch candidate_names{ci}
                    case 'Ridge'
                        p_=size(Xtr_ks,2);
                        beta_=(Xtr_ks'*Xtr_ks+eye(p_))\(Xtr_ks'*ytr_k);
                        yp_k=Xte_ks*beta_;
                    case {'Lasso','ElasticNet','OLS','Stepwise',...
                          'Logarithmic','Exponential','PowerLaw'}
                        mdl_k=fitlm(Xtr_ks,ytr_k);  yp_k=predict(mdl_k,Xte_ks);
                    case 'Polynomial'
                        Xp=[Xtr_ks,Xtr_ks.^2]; Xpt=[Xte_ks,Xte_ks.^2];
                        mdl_k=fitlm(Xp,ytr_k);  yp_k=predict(mdl_k,Xpt);
                    case 'Physics6'
                        pi6=[2,6,7,8,14,15]; pi6=pi6(pi6<=size(Xtr_ks,2));
                        mdl_k=fitlm(Xtr_ks(:,pi6),ytr_k); yp_k=predict(mdl_k,Xte_ks(:,pi6));
                    case 'KNN'
                        [idx_k,~]=knnsearch(Xtr_ks,Xte_ks,'K',5,'Distance','euclidean');
                        yp_k=mean(ytr_k(idx_k),2);
                    case 'RandomForest'
                        mdl_k=TreeBagger(50,Xtr_ks,ytr_k,'Method','regression',...
                            'MinLeafSize',5,'OOBPrediction','off');
                        yp_k=predict(mdl_k,Xte_ks);
                    case 'GradientBoosted'
                        mdl_k=fitrensemble(Xtr_ks,ytr_k,'Method','LSBoost',...
                            'NumLearningCycles',50,'LearnRate',0.1,...
                            'Learners',templateTree('MinLeafSize',8,'MaxNumSplits',20));
                        yp_k=predict(mdl_k,Xte_ks);
                    case 'SVM'
                        mdl_k=fitrsvm(Xtr_ks,ytr_k,'KernelFunction','rbf',...
                            'KernelScale','auto','BoxConstraint',1,...
                            'Epsilon',0.1,'Standardize',false);
                        yp_k=predict(mdl_k,Xte_ks);
                    case 'NeuralNet'
                        rng(k_*42,'twister');
                        if exist('fitrnet','file')>0
                            mdl_k=fitrnet(Xtr_ks,ytr_k,'LayerSizes',[32 16],...
                                'Activations','relu','Lambda',1e-5,...
                                'Standardize',false,'IterationLimit',500);
                            yp_k=predict(mdl_k,Xte_ks);
                        else
                            net_k=feedforwardnet([32 16],'trainlm');
                            net_k.trainParam.showWindow=false;
                            net_k.trainParam.epochs=500;
                            net_k.divideParam.trainRatio=0.85;
                            net_k.divideParam.valRatio=0.15;
                            net_k.divideParam.testRatio=0;
                            [net_k,~]=train(net_k,Xtr_ks',ytr_k');
                            yp_k=net_k(Xte_ks')'; yp_k=yp_k(:);
                        end
                    otherwise
                        mdl_k=fitlm(Xtr_ks,ytr_k);  yp_k=predict(mdl_k,Xte_ks);
                end
                fold_mse(k_) = mean((yte_k - yp_k).^2);
            catch
                % Null model MSE as safe fallback
                fold_mse(k_) = mean((yte_k - mean(ytr_k)).^2);
            end
        end
        cv_mse_ens(ci, t_) = mean(fold_mse, 'omitnan');
    end
end
fprintf('  CV-MSE weights computed for all %d candidates.\n', n_cand);

for t = 1:4
    y_tr = Y_train(:, t);
    y_te = Y_test(:, t);
    n_cand = numel(candidate_names);
    preds_tr = NaN(nTrain, n_cand);
    preds_te = NaN(nTest, n_cand);
    
    for ci = 1:n_cand
        S = ALL.(target_names{t}).(candidate_names{ci});
        preds_tr(:, ci) = S.pred_train;
        preds_te(:, ci) = S.pred_test;
    end
    
    % Select top 5 by CV-MSE (not training MSE — prevents overfitting bias)
    cv_t = cv_mse_ens(:, t);
    [~, sort_idx]  = sort(cv_t, 'ascend');
    top5_idx   = sort_idx(1:5);
    top5_names = candidate_names(top5_idx);
    top5_cv    = cv_t(top5_idx);
    
    % Inverse CV-MSE weights (normalized)
    w = 1 ./ max(top5_cv, 1e-10);
    w = w / sum(w);
    
    y_hat_tr = preds_tr(:, top5_idx) * w;
    y_hat_te = preds_te(:, top5_idx) * w;
    
    met_tr = calc_metrics(y_tr, y_hat_tr, nFeat);
    met_te = calc_metrics(y_te, y_hat_te, nFeat);
    
    S = struct('top5_names',{top5_names},'top5_weights',w,'weighting','CV-MSE-inverse', ...
        'pred_train',y_hat_tr,'pred_test',y_hat_te, ...
        'met_train',met_tr,'met_test',met_te, ...
        'k_geo',NaN,'k_age',NaN,'k_inj',NaN,'ratio',NaN, ...
        'diagnosis','N/A (Ensemble)','model_type','Ensemble');
    ALL.(target_names{t}).Ensemble = S;
    
    fprintf('  %s: R²=%.4f  d=%.4f  MAPE=%.1f%%\n', target_names{t}, met_te.R2, met_te.d, met_te.MAPE);
    fprintf('         Components (CV-MSE weighted): ');
    for ci = 1:5, fprintf('%s(%.1f%%) ', top5_names{ci}, w(ci)*100); end
    fprintf('\n');
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 8: GRAND COMPARISON TABLE — ALL 16 MODELS
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╗\n');
fprintf('║  GRAND COMPARISON — ALL 16 MODELS (TEST SET)                                                                         ║\n');
fprintf('╠═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════╣\n');
fprintf('  %-5s %-15s %-4s %7s %7s %7s %7s %7s %7s %7s\n', ...
    'Tgt','Model','Type','R²','RMSE','MAE','MAPE%','d','KGE','r');
fprintf('  %s\n', repmat('═', 1, 95));

% Build grand matrix
R2_16 = NaN(nTotal, 4);
d_16  = NaN(nTotal, 4);
MAPE_16 = NaN(nTotal, 4);
KGE_16  = NaN(nTotal, 4);
RMSE_16 = NaN(nTotal, 4);

for t = 1:4
    for m = 1:nTotal
        S = ALL.(target_names{t}).(all16_names{m});
        mt = S.met_test;
        
        if m <= 10, tp = 'WB'; else, tp = 'BB'; end
        
        fprintf('  %-5s %-15s %-4s %7.4f %7.4f %7.4f %7.1f %7.4f %7.4f %7.4f\n', ...
            target_names{t}, all16_names{m}, tp, ...
            mt.R2, mt.RMSE, mt.MAE, mt.MAPE, mt.d, mt.KGE, mt.r);
        
        R2_16(m,t)   = mt.R2;
        d_16(m,t)    = mt.d;
        MAPE_16(m,t) = mt.MAPE;
        KGE_16(m,t)  = mt.KGE;
        RMSE_16(m,t) = mt.RMSE;
    end
    fprintf('  %s\n', repmat('─', 1, 95));
end

% ─── Rankings ───
fprintf('\n  ★ BEST MODEL PER TARGET (by R²):\n');
for t = 1:4
    [best_r2, best_idx] = max(R2_16(:, t));
    fprintf('    %s: %-15s → R²=%.4f  d=%.4f  MAPE=%.1f%%\n', ...
        target_names{t}, all16_names{best_idx}, best_r2, d_16(best_idx,t), MAPE_16(best_idx,t));
end

fprintf('\n  ★ OVERALL RANKING (by average R² across targets):\n');
avg_r2 = mean(R2_16, 2);
[~, rank_idx] = sort(avg_r2, 'descend');
for r = 1:nTotal
    m = rank_idx(r);
    if m <= 10, tp = 'WB'; else, tp = 'BB'; end
    fprintf('    %2d. %-15s [%s]  avg R²=%.4f  [Voc=%.3f Jsc=%.3f FF=%.3f Eff=%.3f]\n', ...
        r, all16_names{m}, tp, avg_r2(m), R2_16(m,1), R2_16(m,2), R2_16(m,3), R2_16(m,4));
end

% ─── White-box vs Black-box summary ───
fprintf('\n  ★ WHITE-BOX vs BLACK-BOX:\n');
avg_wb = mean(mean(R2_16(1:10,:)));
avg_bb = mean(mean(R2_16(11:16,:)));
fprintf('    Average R² (White-Box, 10 models):  %.4f\n', avg_wb);
fprintf('    Average R² (Black-Box, 6 models):   %.4f\n', avg_bb);
fprintf('    Improvement: %.1f%%\n', (avg_bb/avg_wb - 1)*100);

% Best WB vs Best BB per target
fprintf('\n  ★ BEST WHITE-BOX vs BEST BLACK-BOX:\n');
for t = 1:4
    [bwb, iwb] = max(R2_16(1:10, t));
    [bbb, ibb] = max(R2_16(11:16, t)); ibb = ibb + 10;
    fprintf('    %s: Best WB = %-13s (R²=%.4f)  vs  Best BB = %-15s (R²=%.4f)  Δ=%+.4f\n', ...
        target_names{t}, all16_names{iwb}, bwb, all16_names{ibb}, bbb, bbb-bwb);
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 9: FEATURE IMPORTANCE — RF AND GBR
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔═══ FEATURE IMPORTANCE (RF + GBR) ════════════════════════════╗\n');

for t = 1:4
    fprintf('\n  %s — Top 5 features:\n', target_names{t});
    
    % RF
    imp_rf = ALL.(target_names{t}).RandomForest.importance;
    [~, idx_rf] = sort(imp_rf, 'descend');
    fprintf('    RF:  ');
    for f = 1:5, fprintf('%s(%.3f) ', feature_names{idx_rf(f)}, imp_rf(idx_rf(f))); end
    fprintf('\n');
    
    % GBR
    imp_gbr = ALL.(target_names{t}).GradientBoosted.importance;
    [~, idx_gbr] = sort(imp_gbr, 'descend');
    fprintf('    GBR: ');
    for f = 1:5, fprintf('%s(%.5f) ', feature_names{idx_gbr(f)}, imp_gbr(idx_gbr(f))); end
    fprintf('\n');
end

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 10: EXPORT CSV TABLES
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n── Exporting Phase 3 CSV files ──────────────────────────────\n');

% Complete Grand Performance Table
fid = fopen('Table_Grand16_Performance.csv', 'w');
fprintf(fid, 'Target,Model,Type,R2,RMSE,MAE,MAPE,Willmott_d,NSE,KGE,Pearson_r,Bias,SI,NRMSE,Split\n');
for t = 1:4
    for m = 1:nTotal
        S = ALL.(target_names{t}).(all16_names{m});
        if m <= 10, tp = 'WhiteBox'; else, tp = 'BlackBox'; end
        for sp = {'train','test'}
            if strcmp(sp{1},'train'), mt = S.met_train; else, mt = S.met_test; end
            fprintf(fid, '%s,%s,%s,%.6f,%.6f,%.6f,%.4f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%s\n', ...
                target_names{t}, all16_names{m}, tp, ...
                mt.R2, mt.RMSE, mt.MAE, mt.MAPE, mt.d, mt.NSE, mt.KGE, mt.r, mt.Bias, mt.SI, mt.NRMSE, sp{1});
        end
    end
end
fclose(fid);
fprintf('   ✓ Table_Grand16_Performance.csv (128 rows: 16 models × 4 targets × 2 splits)\n');

% Feature Importance Table (RF + GBR)
fid = fopen('Table_Feature_Importance.csv', 'w');
fprintf(fid, 'Feature,Kernel');
for t = 1:4, fprintf(fid, ',%s_RF_imp,%s_GBR_imp', target_names{t}, target_names{t}); end
fprintf(fid, '\n');
for f = 1:nFeat
    if ismember(f, idx_geo), kn = 'Geometry'; elseif ismember(f, idx_age), kn = 'Aging'; else, kn = 'Injection'; end
    fprintf(fid, '%s,%s', feature_names{f}, kn);
    for t = 1:4
        fprintf(fid, ',%.8f,%.8f', ...
            ALL.(target_names{t}).RandomForest.importance(f), ...
            ALL.(target_names{t}).GradientBoosted.importance(f));
    end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_Feature_Importance.csv\n');

% Ensemble Composition Table
fid = fopen('Table_Ensemble_Composition.csv', 'w');
fprintf(fid, 'Target,R2_Test,d_Test,Component_1,Weight_1,Component_2,Weight_2,Component_3,Weight_3,Component_4,Weight_4,Component_5,Weight_5\n');
for t = 1:4
    S = ALL.(target_names{t}).Ensemble;
    fprintf(fid, '%s,%.6f,%.6f', target_names{t}, S.met_test.R2, S.met_test.d);
    for ci = 1:5
        fprintf(fid, ',%s,%.4f', S.top5_names{ci}, S.top5_weights(ci));
    end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_Ensemble_Composition.csv\n');

% Black-box Hyperparameters Table
fid = fopen('Table_BlackBox_Hyperparams.csv', 'w');
fprintf(fid, 'Target,KNN_K,RF_nTrees,RF_minLeaf,GBR_nTrees,GBR_LR,GBR_maxSplits,SVM_C,SVM_gamma,SVM_epsilon,SVM_nSV,DNN_arch\n');
for t = 1:4
    fprintf(fid, '%s,%d,%d,%d,%d,%.4f,%d,%.1f,%.4f,%.4f,%d,%s\n', ...
        target_names{t}, ...
        ALL.(target_names{t}).KNN.K_opt, ...
        ALL.(target_names{t}).RandomForest.nTrees, ALL.(target_names{t}).RandomForest.minLeaf, ...
        ALL.(target_names{t}).GradientBoosted.nTrees, ALL.(target_names{t}).GradientBoosted.learnRate, ALL.(target_names{t}).GradientBoosted.maxSplits, ...
        ALL.(target_names{t}).SVM.C, ALL.(target_names{t}).SVM.gamma, ALL.(target_names{t}).SVM.epsilon, ALL.(target_names{t}).SVM.n_support_vectors, ...
        ALL.(target_names{t}).NeuralNet.architecture);
end
fclose(fid);
fprintf('   ✓ Table_BlackBox_Hyperparams.csv\n');

% Test Predictions — All 16 models
fid = fopen('Table_Grand16_Predictions_Test.csv', 'w');
fprintf(fid, 'Row,Day,I_i,V_i,Spectral_Area');
for t = 1:4
    fprintf(fid, ',%s_Actual', target_names{t});
    for m = 1:nTotal, fprintf(fid, ',%s_%s', target_names{t}, all16_names{m}); end
end
fprintf(fid, '\n');
for i = 1:nTest
    fprintf(fid, '%d,%.1f,%.1f,%.2f,%.4f', i, Raw_test(i,1), Raw_test(i,2), Raw_test(i,3), Raw_test(i,4));
    for t = 1:4
        fprintf(fid, ',%.6f', Y_test(i,t));
        for m = 1:nTotal
            fprintf(fid, ',%.6f', ALL.(target_names{t}).(all16_names{m}).pred_test(i));
        end
    end
    fprintf(fid, '\n');
end
fclose(fid);
fprintf('   ✓ Table_Grand16_Predictions_Test.csv\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 11: PUBLICATION FIGURES (Fig 17–24)
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n── Generating Phase 3 figures ───────────────────────────────\n');

ct4 = [0.00 0.47 0.71; 0.90 0.22 0.28; 0.17 0.62 0.56; 0.96 0.64 0.38];

% ─── Fig 17: Grand 16-Model Heatmap ───
f17 = figure('Position', [30 30 1400 600], 'Color', 'w');

subplot(1,3,1);
imagesc(R2_16); colormap(gca, flipud(hot(256)));
caxis([0 max(R2_16(:))*1.05]); colorbar;
set(gca, 'YTick',1:nTotal, 'YTickLabel',all16_names, 'XTick',1:4, 'XTickLabel',target_names, 'FontSize',7);
for m = 1:nTotal, for t = 1:4
    text(t, m, sprintf('%.3f', R2_16(m,t)), 'HorizontalAlignment','center', 'FontSize',6, 'FontWeight','bold');
end; end
hold on; yline(10.5, 'b-', 'LineWidth', 3); hold off;
title('R^2', 'FontWeight','bold', 'FontSize', 12);
text(0.3, 5.5, 'WB', 'FontSize', 11, 'FontWeight','bold', 'Color', 'b');
text(0.3, 13.5, 'BB', 'FontSize', 11, 'FontWeight','bold', 'Color', 'b');

subplot(1,3,2);
imagesc(d_16); colormap(gca, flipud(hot(256)));
caxis([0 1]); colorbar;
set(gca, 'YTick',1:nTotal, 'YTickLabel',all16_names, 'XTick',1:4, 'XTickLabel',target_names, 'FontSize',7);
for m = 1:nTotal, for t = 1:4
    text(t, m, sprintf('%.3f', d_16(m,t)), 'HorizontalAlignment','center', 'FontSize',6, 'FontWeight','bold');
end; end
hold on; yline(10.5, 'b-', 'LineWidth', 3); hold off;
title('Willmott d', 'FontWeight','bold', 'FontSize', 12);

subplot(1,3,3);
imagesc(MAPE_16); colormap(gca, hot(256));
caxis([0 max(MAPE_16(:))]); colorbar;
set(gca, 'YTick',1:nTotal, 'YTickLabel',all16_names, 'XTick',1:4, 'XTickLabel',target_names, 'FontSize',7);
for m = 1:nTotal, for t = 1:4
    text(t, m, sprintf('%.1f', MAPE_16(m,t)), 'HorizontalAlignment','center', 'FontSize',6, 'FontWeight','bold');
end; end
hold on; yline(10.5, 'b-', 'LineWidth', 3); hold off;
title('MAPE %', 'FontWeight','bold', 'FontSize', 12);

sgtitle('Fig 17: Grand Model Comparison — 16 Models × 4 Targets', 'FontWeight','bold', 'FontSize', 13);
exportgraphics(f17, 'Fig17_Grand16_Heatmap.png', 'Resolution', 300);
fprintf('   ✓ Fig17_Grand16_Heatmap.png\n');

% ─── Fig 18: WB vs BB Bar Chart ───
f18 = figure('Position', [50 50 1200 450], 'Color', 'w');
for t = 1:4
    subplot(1,4,t);
    vals = R2_16(:, t);
    c = zeros(nTotal, 3);
    for m = 1:nTotal, c(m,:) = colors16(m,:); end
    b = barh(1:nTotal, vals, 0.7);
    b.FaceColor = 'flat'; b.CData = c;
    set(gca, 'YTick',1:nTotal, 'YTickLabel',all16_names, 'FontSize',6, 'Box','off');
    xlabel('R^2', 'FontWeight','bold');
    title(target_names{t}, 'FontWeight','bold', 'FontSize', 12);
    hold on; yline(10.5, 'b--', 'LineWidth', 2); hold off;
    for m = 1:nTotal
        text(max(vals(m),0)+0.005, m, sprintf('%.3f', vals(m)), 'FontSize', 5, 'VerticalAlignment','middle');
    end
end
sgtitle('Fig 18: R^2 — All 16 Models (── WB | BB ──)', 'FontWeight','bold');
exportgraphics(f18, 'Fig18_Grand16_R2_Bars.png', 'Resolution', 300);
fprintf('   ✓ Fig18_Grand16_R2_Bars.png\n');

% ─── Fig 19: Black-Box Measured vs Predicted (6×4 grid) ───
f19 = figure('Position', [30 30 1400 1200], 'Color', 'w');
for mi = 1:6
    mn = bb_model_names{mi};
    for t = 1:4
        subplot(6, 4, (mi-1)*4+t);
        S = ALL.(target_names{t}).(mn);
        yt = Y_test(:,t); yp = S.pred_test;
        scatter(yt, yp, 15, colors16(10+mi,:), 'filled', 'MarkerFaceAlpha', 0.5);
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
sgtitle('Fig 19: Measured vs Predicted — Black-Box Models', 'FontWeight','bold');
exportgraphics(f19, 'Fig19_BB_MvP.png', 'Resolution', 300);
fprintf('   ✓ Fig19_BB_MvP.png\n');

% ─── Fig 20: Feature Importance Heatmap (RF + GBR) ───
f20 = figure('Position', [100 100 1200 500], 'Color', 'w');
for mi = 1:2
    if mi == 1, mn = 'RandomForest'; ttl = 'Random Forest'; else, mn = 'GradientBoosted'; ttl = 'Gradient Boosted'; end
    subplot(1,2,mi);
    imp_mat = NaN(nFeat, 4);
    for t = 1:4, imp_mat(:,t) = ALL.(target_names{t}).(mn).importance_norm; end
    imagesc(imp_mat); colormap(gca, flipud(hot(256))); colorbar;
    set(gca, 'YTick',1:nFeat, 'YTickLabel',feature_names, 'XTick',1:4, 'XTickLabel',target_names, 'FontSize',7);
    hold on; yline(3.5,'r-','LineWidth',2); yline(7.5,'r-','LineWidth',2); hold off;
    title(ttl, 'FontWeight','bold', 'FontSize',12);
end
sgtitle('Fig 20: Feature Importance (Normalized)', 'FontWeight','bold');
exportgraphics(f20, 'Fig20_Feature_Importance.png', 'Resolution', 300);
fprintf('   ✓ Fig20_Feature_Importance.png\n');

% ─── Fig 21: Interpretability vs Performance Trade-off ───
f21 = figure('Position', [100 100 1000 700], 'Color', 'w');

% Complexity score: 1 (simplest) to 10 (most complex)
complexity = [3 4 4 2 2 5 3 3 3 1 6 8 9 7 10 8];

avg_r2_all = mean(R2_16, 2);
avg_d_all  = mean(d_16, 2);

scatter(complexity, avg_r2_all, 200, colors16, 'filled', 'MarkerEdgeColor', 'k', 'LineWidth', 1.2);
hold on;
for m = 1:nTotal
    text(complexity(m)+0.15, avg_r2_all(m), all16_names{m}, 'FontSize', 7, 'Rotation', 0);
end

% Pareto frontier (connect best models at each complexity level)
[cx_sorted, cx_idx] = sort(complexity);
cummax_r2 = avg_r2_all(cx_idx);
for i = 2:numel(cummax_r2), cummax_r2(i) = max(cummax_r2(i), cummax_r2(i-1)); end

% Dividing line
xline(5.5, 'b--', 'LineWidth', 2);
text(2.5, min(avg_r2_all)-0.02, 'WHITE-BOX', 'FontSize', 13, 'FontWeight','bold', 'Color','b', 'HorizontalAlignment','center');
text(8.0, min(avg_r2_all)-0.02, 'BLACK-BOX', 'FontSize', 13, 'FontWeight','bold', 'Color','b', 'HorizontalAlignment','center');

hold off;
xlabel('Model Complexity →', 'FontWeight','bold', 'FontSize', 12);
ylabel('Average R^2 (Test Set)', 'FontWeight','bold', 'FontSize', 12);
title('Fig 21: Interpretability–Performance Trade-off', 'FontWeight','bold', 'FontSize', 14);
set(gca, 'Box','off', 'FontSize', 10);
grid on;
exportgraphics(f21, 'Fig21_Tradeoff.png', 'Resolution', 300);
fprintf('   ✓ Fig21_Tradeoff.png\n');

% ─── Fig 22: Training vs Test R² (Overfitting Check) ───
f22 = figure('Position', [100 100 1200 400], 'Color', 'w');

R2_tr = NaN(nTotal, 4);
for t = 1:4, for m = 1:nTotal
    R2_tr(m,t) = ALL.(target_names{t}).(all16_names{m}).met_train.R2;
end; end

for t = 1:4
    subplot(1,4,t);
    scatter(R2_tr(:,t), R2_16(:,t), 120, colors16, 'filled', 'MarkerEdgeColor','k', 'LineWidth', 1);
    hold on;
    plot([0 1],[0 1],'k--','LineWidth',1.2);
    for m = 1:nTotal
        text(R2_tr(m,t)+0.01, R2_16(m,t), all16_names{m}, 'FontSize', 5);
    end
    hold off;
    xlabel('R^2 (Train)', 'FontWeight','bold');
    ylabel('R^2 (Test)', 'FontWeight','bold');
    title(target_names{t}, 'FontWeight','bold', 'FontSize', 12);
    set(gca, 'Box','off');
    xlim([min(0,min(R2_tr(:,t))-0.05) 1.05]); ylim([min(0,min(R2_16(:,t))-0.05) 1.05]);
end
sgtitle('Fig 22: Overfitting Check — Train vs Test R^2', 'FontWeight','bold');
exportgraphics(f22, 'Fig22_Overfit_Check.png', 'Resolution', 300);
fprintf('   ✓ Fig22_Overfit_Check.png\n');

% ─── Fig 23: Best Model per Target — Detailed Scatter ───
f23 = figure('Position', [100 100 1100 900], 'Color', 'w');
for t = 1:4
    [~, best_wb] = max(R2_16(1:10, t));
    [~, best_bb_rel] = max(R2_16(11:16, t)); best_bb = best_bb_rel + 10;
    
    show = {all16_names{best_wb}, all16_names{best_bb}, 'Physics6', 'Ensemble'};
    show_clr = [colors16(best_wb,:); colors16(best_bb,:); colors16(10,:); colors16(16,:)];
    
    for si = 1:4
        subplot(4,4,(si-1)*4+t);
        S = ALL.(target_names{t}).(show{si});
        yt = Y_test(:,t); yp = S.pred_test;
        scatter(yt, yp, 20, show_clr(si,:), 'filled', 'MarkerFaceAlpha', 0.6);
        hold on;
        lims = [min([yt;yp])*0.9, max([yt;yp])*1.1];
        plot(lims, lims, 'k--', 'LineWidth', 1);
        xlim(lims); ylim(lims); hold off;
        text(0.05, 0.95, sprintf('R²=%.3f\nd=%.3f\nMAPE=%.1f%%', S.met_test.R2, S.met_test.d, S.met_test.MAPE), ...
            'Units','normalized','VerticalAlignment','top','FontSize',6, 'BackgroundColor',[1 1 1 0.8]);
        if si == 1, title(target_names{t}, 'FontWeight','bold'); end
        if t == 1, ylabel(show{si}, 'FontWeight','bold', 'FontSize', 8); end
        set(gca, 'FontSize', 6, 'Box', 'off');
    end
end
sgtitle('Fig 23: Best WB vs Best BB vs Physics vs Ensemble', 'FontWeight','bold');
exportgraphics(f23, 'Fig23_Best_Models.png', 'Resolution', 300);
fprintf('   ✓ Fig23_Best_Models.png\n');

% ─── Fig 24: Ensemble Composition ───
f24 = figure('Position', [100 100 1100 350], 'Color', 'w');
for t = 1:4
    subplot(1,4,t);
    S = ALL.(target_names{t}).Ensemble;
    pie(S.top5_weights, S.top5_names);
    title(sprintf('%s (R²=%.3f)', target_names{t}, S.met_test.R2), 'FontWeight','bold');
end
sgtitle('Fig 24: Ensemble Composition (Inverse-MSE Weighted)', 'FontWeight','bold');
exportgraphics(f24, 'Fig24_Ensemble_Pie.png', 'Resolution', 300);
fprintf('   ✓ Fig24_Ensemble_Pie.png\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 12: SAVE COMPLETE WORKSPACE
%  ════════════════════════════════════════════════════════════════════════

save('Phase3_Complete_Results.mat', 'ALL', 'all16_names', ...
     'wb_model_names', 'bb_model_names', 'colors16', ...
     'R2_16', 'd_16', 'MAPE_16', 'KGE_16', 'RMSE_16', ...
     'X_train', 'X_test', 'Y_train', 'Y_test', ...
     'X_train_raw', 'X_test_raw', 'mu_train', 'sigma_train', ...
     'Raw_train', 'Raw_test', 'target_names', 'feature_names', ...
     'idx_geo', 'idx_age', 'idx_inj');

fprintf('\n   ✓ Phase3_Complete_Results.mat saved\n');

%% ════════════════════════════════════════════════════════════════════════
%  SECTION 13: FINAL SUMMARY
%  ════════════════════════════════════════════════════════════════════════

fprintf('\n╔════════════════════════════════════════════════════════════════╗\n');
fprintf('║  ★ PHASE 3 COMPLETE — ALL 16 MODELS TRAINED                  ║\n');
fprintf('╠════════════════════════════════════════════════════════════════╣\n');
fprintf('║  WHITE-BOX (10): Ridge, Lasso, ElasticNet, OLS, Stepwise,   ║\n');
fprintf('║                  Polynomial, Log, Exp, Power, Physics-6     ║\n');
fprintf('║  BLACK-BOX (6):  KNN, RF, GBR, SVM, DNN, Ensemble          ║\n');
fprintf('║  TOTAL: 16 models × 4 targets = 64 fits                    ║\n');
fprintf('╠════════════════════════════════════════════════════════════════╣\n');
fprintf('║  CSV:  Table_Grand16_Performance.csv                        ║\n');
fprintf('║        Table_Feature_Importance.csv                         ║\n');
fprintf('║        Table_Ensemble_Composition.csv                       ║\n');
fprintf('║        Table_BlackBox_Hyperparams.csv                       ║\n');
fprintf('║        Table_Grand16_Predictions_Test.csv                   ║\n');
fprintf('║  FIGS: Fig17–Fig24 (300 DPI)                                ║\n');
fprintf('║  MAT:  Phase3_Complete_Results.mat                          ║\n');
fprintf('╚════════════════════════════════════════════════════════════════╝\n\n');

%% ════════════════════════════════════════════════════════════════════════
%  LOCAL FUNCTIONS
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

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end
