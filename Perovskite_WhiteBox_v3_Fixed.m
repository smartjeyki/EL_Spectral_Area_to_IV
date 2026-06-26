%% =========================================================================
%  PEROVSKITE SOLAR CELL: PHYSICS-INFORMED LINEAR REGRESSION
%  (White-Box Modeling with Pre-defined Features)
%  =========================================================================
%  Author: Jeykishan Kumar K
%  Affiliation: CPRI / IISc Bengaluru
%  Date: February 2025
%  
%  IMPORTANT CLARIFICATION:
%  ------------------------
%  This is NOT true Symbolic Regression!
%  This is REGULARIZED LINEAR REGRESSION with pre-defined physics features.
%  
%  What this does:
%    Y = β₀ + β₁×f₁ + β₂×f₂ + ... + β₁₅×f₁₅
%    (Finds coefficients for pre-defined features)
%  
%  True Symbolic Regression (PySR) would:
%    Automatically DISCOVER the equation structure
%    e.g., Y = a×log(SA) + b×exp(-t/τ) + c×√(V×I)
%  
%  For TRUE symbolic regression, use PySR (Python) - see companion file.
%  =========================================================================

clear; clc; close all;

%% =========================================================================
%  SECTION 1: CONFIGURATION
%  =========================================================================
fprintf('=======================================================================\n');
fprintf('PHYSICS-INFORMED LINEAR REGRESSION (White-Box Modeling)\n');
fprintf('=======================================================================\n');
fprintf('NOTE: This fits coefficients to pre-defined features.\n');
fprintf('      For true symbolic regression, use PySR (Python).\n');
fprintf('=======================================================================\n\n');

% File path
dataPath = 'F:\OneDrive - Indian Institute of Science\jkpython\Spectra\DataFull.xlsx';
if ~isfile(dataPath)
    dataPath = 'C:\Users\HP\OneDrive - Indian Institute of Science\jkpython\Spectra\DataFull.xlsx';
end
trainingSheet = 'Training';
testSheet = 'Test';

%% =========================================================================
%  SECTION 2: LOAD DATA
%  =========================================================================
fprintf('Loading data...\n');

% Read as matrix to avoid column name issues
trainMatrix = readmatrix(dataPath, 'Sheet', trainingSheet);
testMatrix = readmatrix(dataPath, 'Sheet', testSheet);

% Skip header if NaN in first row
if any(isnan(trainMatrix(1, 1:8)))
    trainMatrix = trainMatrix(2:end, :);
end
if any(isnan(testMatrix(1, 1:8)))
    testMatrix = testMatrix(2:end, :);
end

% Extract data
Day_train = trainMatrix(:, 1);
I_i_train = trainMatrix(:, 2);
V_i_train = trainMatrix(:, 3);
SA_train = trainMatrix(:, 4);
Voc_train = trainMatrix(:, 5);
Jsc_train = trainMatrix(:, 6);
FF_train = trainMatrix(:, 7);
Eff_train = trainMatrix(:, 8);
X_train = trainMatrix(:, 10:24);

Day_test = testMatrix(:, 1);
I_i_test = testMatrix(:, 2);
V_i_test = testMatrix(:, 3);
SA_test = testMatrix(:, 4);
Voc_test = testMatrix(:, 5);
Jsc_test = testMatrix(:, 6);
FF_test = testMatrix(:, 7);
Eff_test = testMatrix(:, 8);
X_test = testMatrix(:, 10:24);

% Remove NaN rows
validTrain = ~any(isnan([trainMatrix(:,1:8), X_train]), 2);
validTest = ~any(isnan([testMatrix(:,1:8), X_test]), 2);

Day_train = Day_train(validTrain); I_i_train = I_i_train(validTrain);
V_i_train = V_i_train(validTrain); SA_train = SA_train(validTrain);
Voc_train = Voc_train(validTrain); Jsc_train = Jsc_train(validTrain);
FF_train = FF_train(validTrain); Eff_train = Eff_train(validTrain);
X_train = X_train(validTrain, :);

Day_test = Day_test(validTest); I_i_test = I_i_test(validTest);
V_i_test = V_i_test(validTest); SA_test = SA_test(validTest);
Voc_test = Voc_test(validTest); Jsc_test = Jsc_test(validTest);
FF_test = FF_test(validTest); Eff_test = Eff_test(validTest);
X_test = X_test(validTest, :);

Y_train = [Voc_train, Jsc_train, FF_train, Eff_train];
Y_test = [Voc_test, Jsc_test, FF_test, Eff_test];

targetNames = {'Voc', 'Jsc', 'FF', 'Eff'};
targetUnits = {'V', 'mA/cm²', '', '%'};
featureNames = {'SA_Norm', 'ln_SA', 'SA_sq', 'Day_lin', 'Day_sq', ...
                'exp_decay', 'SA_norm_exp', 'V_inj', 'exp_V_over_Vt', ...
                'Day_over_SA', 'inv_V', 'I_sq', 'SA_over_V', 'P_inj', 'I_inj'};

fprintf('Training: %d samples, Test: %d samples\n\n', size(X_train,1), size(X_test,1));

%% =========================================================================
%  SECTION 3: CONSTANTS
%  =========================================================================
Day_max = 15; I_max = 150; V_max = 6.2; SA_max = 1081.01; tau = 5;

%% =========================================================================
%  SECTION 4: METRICS FUNCTIONS
%  =========================================================================
calcR2 = @(y, yp) 1 - sum((y - yp).^2) / sum((y - mean(y)).^2);
calcAdjR2 = @(y, yp, n, p) 1 - (1 - calcR2(y, yp)) * (n - 1) / (n - p - 1);
calcRMSE = @(y, yp) sqrt(mean((y - yp).^2));
calcMAE = @(y, yp) mean(abs(y - yp));
calcD = @(y, yp) 1 - sum((yp - y).^2) / sum((abs(yp - mean(y)) + abs(y - mean(y))).^2);
calcMAPE = @(y, yp) 100 * mean(abs((y - yp) ./ (y + 1e-10)));

%% =========================================================================
%  SECTION 5: RIDGE REGRESSION WITH OPTIMAL LAMBDA
%  =========================================================================
fprintf('=======================================================================\n');
fprintf('RIDGE REGRESSION: OPTIMAL LAMBDA SEARCH\n');
fprintf('=======================================================================\n\n');

lambdaValues = logspace(-6, 3, 100);
K = 5;
cv = cvpartition(size(X_train, 1), 'KFold', K);

X_train_aug = [ones(size(X_train, 1), 1), X_train];
X_test_aug = [ones(size(X_test, 1), 1), X_test];

optimalLambda = zeros(4, 1);
ridgeResults = struct();

for t = 1:4
    y = Y_train(:, t);
    cvErrors = zeros(length(lambdaValues), 1);
    
    for l = 1:length(lambdaValues)
        lambda = lambdaValues(l);
        foldErrors = zeros(K, 1);
        
        for k = 1:K
            trainIdx = training(cv, k);
            valIdx = test(cv, k);
            
            Xtr = X_train_aug(trainIdx, :);
            Xval = X_train_aug(valIdx, :);
            ytr = y(trainIdx);
            yval = y(valIdx);
            
            I_reg = eye(size(Xtr, 2));
            I_reg(1, 1) = 0;
            beta = (Xtr' * Xtr + lambda * I_reg) \ (Xtr' * ytr);
            
            foldErrors(k) = mean((yval - Xval * beta).^2);
        end
        cvErrors(l) = mean(foldErrors);
    end
    
    [~, optIdx] = min(cvErrors);
    optimalLambda(t) = lambdaValues(optIdx);
    
    fprintf('%s: Optimal λ = %.6f\n', targetNames{t}, optimalLambda(t));
    
    ridgeResults.(targetNames{t}).lambdaValues = lambdaValues;
    ridgeResults.(targetNames{t}).cvErrors = cvErrors;
end
fprintf('\n');

%% =========================================================================
%  SECTION 6: FIT FINAL MODELS
%  =========================================================================
fprintf('=======================================================================\n');
fprintf('FINAL MODEL FITTING AND EVALUATION\n');
fprintf('=======================================================================\n\n');

finalResults = struct();
models = {'OLS', 'Ridge', 'Lasso', 'ElasticNet'};

for t = 1:4
    targetName = targetNames{t};
    y_train = Y_train(:, t);
    y_test = Y_test(:, t);
    
    fprintf('--- %s ---\n', targetName);
    
    for m = 1:4
        modelName = models{m};
        
        switch modelName
            case 'OLS'
                beta = X_train_aug \ y_train;
                hp = NaN;
            case 'Ridge'
                lambda = optimalLambda(t);
                I_reg = eye(size(X_train_aug, 2));
                I_reg(1, 1) = 0;
                beta = (X_train_aug' * X_train_aug + lambda * I_reg) \ (X_train_aug' * y_train);
                hp = lambda;
            case 'Lasso'
                [B, FitInfo] = lasso(X_train, y_train, 'CV', K, 'Alpha', 1);
                optIdx = FitInfo.IndexMinMSE;
                beta = [FitInfo.Intercept(optIdx); B(:, optIdx)];
                hp = FitInfo.Lambda(optIdx);
            case 'ElasticNet'
                [B, FitInfo] = lasso(X_train, y_train, 'CV', K, 'Alpha', 0.5);
                optIdx = FitInfo.IndexMinMSE;
                beta = [FitInfo.Intercept(optIdx); B(:, optIdx)];
                hp = FitInfo.Lambda(optIdx);
        end
        
        yp_train = X_train_aug * beta;
        yp_test = X_test_aug * beta;
        
        R2_test = calcR2(y_test, yp_test);
        AdjR2_test = calcAdjR2(y_test, yp_test, length(y_test), 15);
        RMSE_test = calcRMSE(y_test, yp_test);
        d_test = calcD(y_test, yp_test);
        
        fprintf('  %s: R²=%.4f, Adj.R²=%.4f, RMSE=%.4f, d=%.4f\n', ...
            modelName, R2_test, AdjR2_test, RMSE_test, d_test);
        
        finalResults.(targetName).(modelName).beta = beta;
        finalResults.(targetName).(modelName).hp = hp;
        finalResults.(targetName).(modelName).y_test = y_test;
        finalResults.(targetName).(modelName).yp_test = yp_test;
        finalResults.(targetName).(modelName).R2 = R2_test;
        finalResults.(targetName).(modelName).AdjR2 = AdjR2_test;
        finalResults.(targetName).(modelName).RMSE = RMSE_test;
        finalResults.(targetName).(modelName).d = d_test;
        finalResults.(targetName).(modelName).residuals = y_test - yp_test;
    end
    fprintf('\n');
end

%% =========================================================================
%  SECTION 7: PRINT EQUATIONS
%  =========================================================================
fprintf('=======================================================================\n');
fprintf('FINAL EQUATIONS (RIDGE REGRESSION)\n');
fprintf('=======================================================================\n\n');

featureNamesEq = {'Intercept', 'SA_Norm', 'ln(SA)', 'SA_sq', 'Day_lin', ...
                  'Day_sq', 'exp_decay', 'SA_norm_exp', 'V_inj', ...
                  'exp_V_over_Vt', 'Day_over_SA', 'inv_V', 'I_sq', ...
                  'SA_over_V', 'P_inj', 'I_inj'};

for t = 1:4
    targetName = targetNames{t};
    beta = finalResults.(targetName).Ridge.beta;
    R2 = finalResults.(targetName).Ridge.R2;
    d = finalResults.(targetName).Ridge.d;
    
    fprintf('%s (R² = %.4f, d = %.4f):\n', targetName, R2, d);
    fprintf('  %s = %.4f\n', targetName, beta(1));
    for f = 2:length(beta)
        if abs(beta(f)) > 1e-6
            if beta(f) >= 0
                fprintf('       + %.6f × %s\n', beta(f), featureNamesEq{f});
            else
                fprintf('       - %.6f × %s\n', abs(beta(f)), featureNamesEq{f});
            end
        end
    end
    fprintf('\n');
end

%% =========================================================================
%  SECTION 8: EXPORT RESULTS
%  =========================================================================
fprintf('=======================================================================\n');
fprintf('EXPORTING RESULTS\n');
fprintf('=======================================================================\n\n');

% Export coefficients
coefMatrix = zeros(4, 16);
for t = 1:4
    coefMatrix(t, :) = finalResults.(targetNames{t}).Ridge.beta';
end
coefTable = array2table(coefMatrix, 'VariableNames', featureNamesEq, 'RowNames', targetNames);
writetable(coefTable, 'WB_Ridge_Coefficients.csv', 'WriteRowNames', true);
fprintf('Saved: WB_Ridge_Coefficients.csv\n');

% Export metrics
metricsData = zeros(4, 4);
for t = 1:4
    r = finalResults.(targetNames{t}).Ridge;
    metricsData(t, :) = [r.R2, r.AdjR2, r.RMSE, r.d];
end
metricsTable = array2table(metricsData, 'VariableNames', {'R2', 'AdjR2', 'RMSE', 'Willmott_d'}, ...
    'RowNames', targetNames);
writetable(metricsTable, 'WB_Ridge_Metrics.csv', 'WriteRowNames', true);
fprintf('Saved: WB_Ridge_Metrics.csv\n\n');

%% =========================================================================
%  SECTION 9: FIGURES (Fixed color issue)
%  =========================================================================
fprintf('Generating figures...\n');

% Define colors properly (RGB values, not names)
targetColors = {[0.898, 0.224, 0.208], ...   % Voc - Red
                [0.118, 0.533, 0.898], ...   % Jsc - Blue
                [0.263, 0.627, 0.278], ...   % FF - Green
                [0.557, 0.141, 0.667]};      % Eff - Purple
orangeColor = [1, 0.6, 0];  % Orange for annotations

% Figure 1: Lambda optimization
fig1 = figure('Position', [100, 100, 1400, 1000]);
for t = 1:4
    subplot(2, 2, t);
    semilogx(ridgeResults.(targetNames{t}).lambdaValues, ...
             ridgeResults.(targetNames{t}).cvErrors, '-', ...
             'Color', targetColors{t}, 'LineWidth', 2);
    hold on;
    [minErr, optIdx] = min(ridgeResults.(targetNames{t}).cvErrors);
    optLambda = ridgeResults.(targetNames{t}).lambdaValues(optIdx);
    plot(optLambda, minErr, 'ko', 'MarkerSize', 10, 'MarkerFaceColor', targetColors{t});
    xlabel('\lambda', 'FontSize', 12, 'FontWeight', 'bold');
    ylabel('CV MSE', 'FontSize', 12, 'FontWeight', 'bold');
    title(sprintf('%s: \\lambda* = %.4f', targetNames{t}, optLambda), ...
        'FontSize', 14, 'FontWeight', 'bold', 'Color', targetColors{t});
    grid on;
    hold off;
end
sgtitle('Ridge: Optimal \lambda Selection', 'FontSize', 18, 'FontWeight', 'bold');
saveas(fig1, 'WB_Fig1_LambdaOptimization.png');
print(fig1, 'WB_Fig1_LambdaOptimization', '-dpng', '-r300');
fprintf('  Saved: WB_Fig1_LambdaOptimization.png\n');

% Figure 2: Measured vs Predicted
fig2 = figure('Position', [100, 100, 1400, 1200]);
targetLabels = {'V_{oc} (V)', 'J_{sc} (mA/cm²)', 'Fill Factor', '\eta (%)'};
for t = 1:4
    subplot(2, 2, t);
    r = finalResults.(targetNames{t}).Ridge;
    scatter(r.y_test, r.yp_test, 60, targetColors{t}, 'filled', 'MarkerFaceAlpha', 0.7);
    hold on;
    lims = [min([r.y_test; r.yp_test]), max([r.y_test; r.yp_test])];
    plot(lims, lims, 'k--', 'LineWidth', 2);
    p = polyfit(r.y_test, r.yp_test, 1);
    plot(lims, polyval(p, lims), 'Color', targetColors{t}, 'LineWidth', 2);
    xlabel(['Measured ', targetLabels{t}], 'FontSize', 12, 'FontWeight', 'bold');
    ylabel(['Predicted ', targetLabels{t}], 'FontSize', 12, 'FontWeight', 'bold');
    title(targetNames{t}, 'FontSize', 16, 'FontWeight', 'bold', 'Color', targetColors{t});
    textStr = sprintf('R² = %.3f\nd = %.3f', r.R2, r.d);
    text(0.05, 0.95, textStr, 'Units', 'normalized', 'VerticalAlignment', 'top', ...
        'FontSize', 11, 'FontWeight', 'bold', 'BackgroundColor', 'white', ...
        'EdgeColor', targetColors{t}, 'LineWidth', 2);
    axis square; grid on;
    hold off;
end
sgtitle('Ridge Regression: Measured vs Predicted', 'FontSize', 18, 'FontWeight', 'bold');
saveas(fig2, 'WB_Fig2_MeasuredVsPredicted.png');
print(fig2, 'WB_Fig2_MeasuredVsPredicted', '-dpng', '-r300');
fprintf('  Saved: WB_Fig2_MeasuredVsPredicted.png\n');

% Figure 3: Coefficients
fig3 = figure('Position', [100, 100, 1600, 1200]);
for t = 1:4
    subplot(2, 2, t);
    beta = finalResults.(targetNames{t}).Ridge.beta(2:end);
    colors = zeros(15, 3);
    for i = 1:15
        if beta(i) >= 0
            colors(i, :) = targetColors{t};
        else
            colors(i, :) = [0.5, 0.5, 0.5];
        end
    end
    barh(1:15, beta, 0.7);
    hold on;
    for i = 1:15
        barh(i, beta(i), 0.7, 'FaceColor', colors(i, :), 'EdgeColor', 'white');
    end
    set(gca, 'YTick', 1:15, 'YTickLabel', featureNames, 'FontSize', 9);
    xlabel('Coefficient', 'FontSize', 12, 'FontWeight', 'bold');
    title(targetNames{t}, 'FontSize', 14, 'FontWeight', 'bold', 'Color', targetColors{t});
    xline(0, 'k-');
    % Fixed: Use RGB color instead of 'orange'
    text(0.98, 0.02, sprintf('Int: %.3f', finalResults.(targetNames{t}).Ridge.beta(1)), ...
        'Units', 'normalized', 'HorizontalAlignment', 'right', ...
        'FontSize', 9, 'FontWeight', 'bold', 'BackgroundColor', [1, 1, 0.9], ...
        'EdgeColor', orangeColor);  % Using orangeColor variable
    grid on;
    hold off;
end
sgtitle('Feature Coefficients (Ridge)', 'FontSize', 18, 'FontWeight', 'bold');
saveas(fig3, 'WB_Fig3_Coefficients.png');
print(fig3, 'WB_Fig3_Coefficients', '-dpng', '-r300');
fprintf('  Saved: WB_Fig3_Coefficients.png\n');

% Figure 4: Residuals
fig4 = figure('Position', [100, 100, 1400, 1000]);
for t = 1:4
    subplot(2, 2, t);
    r = finalResults.(targetNames{t}).Ridge;
    histogram(r.residuals, 20, 'FaceColor', targetColors{t}, 'FaceAlpha', 0.8);
    hold on;
    xline(0, 'k--', 'LineWidth', 2);
    xline(mean(r.residuals), 'r-', 'LineWidth', 2);
    xlabel(['Residual (', targetUnits{t}, ')'], 'FontSize', 12, 'FontWeight', 'bold');
    ylabel('Frequency', 'FontSize', 12, 'FontWeight', 'bold');
    title(targetNames{t}, 'FontSize', 14, 'FontWeight', 'bold', 'Color', targetColors{t});
    text(0.98, 0.95, sprintf('Mean: %.4f\nStd: %.4f', mean(r.residuals), std(r.residuals)), ...
        'Units', 'normalized', 'VerticalAlignment', 'top', 'HorizontalAlignment', 'right', ...
        'FontSize', 10, 'BackgroundColor', 'white', 'EdgeColor', targetColors{t});
    grid on;
    hold off;
end
sgtitle('Residual Distribution', 'FontSize', 18, 'FontWeight', 'bold');
saveas(fig4, 'WB_Fig4_Residuals.png');
print(fig4, 'WB_Fig4_Residuals', '-dpng', '-r300');
fprintf('  Saved: WB_Fig4_Residuals.png\n\n');

%% =========================================================================
%  SECTION 10: SUMMARY
%  =========================================================================
fprintf('=======================================================================\n');
fprintf('SUMMARY\n');
fprintf('=======================================================================\n\n');

fprintf('RIDGE REGRESSION RESULTS (Test Set):\n');
fprintf('%-8s %-10s %-10s %-10s %-10s\n', 'Target', 'R²', 'Adj.R²', 'RMSE', 'd');
fprintf('----------------------------------------------------\n');
for t = 1:4
    r = finalResults.(targetNames{t}).Ridge;
    fprintf('%-8s %-10.4f %-10.4f %-10.4f %-10.4f\n', ...
        targetNames{t}, r.R2, r.AdjR2, r.RMSE, r.d);
end

fprintf('\n');
fprintf('NOTE: These are physics-informed LINEAR models.\n');
fprintf('      For TRUE symbolic regression (discovering equation structure),\n');
fprintf('      use PySR in Python - see companion file.\n');
fprintf('=======================================================================\n');
