clear;close all;clc;tic;
addpath('D:\LRTDMVC-main\multi-view data'); 

%% load datasets
% load('MSRC-v1.mat');k = 15;lambda = 0.001;reg_param = 1e-4;
% load('3Source.mat');k = 85;lambda = 1e-3;reg_param = 1e-2;
 load('20newsgroups.mat');truth = Y;k = 60;lambda = 1;reg_param = 1e-1;

%% parameters of three-way decision
threshold_high = 0.7; 
threshold_low = 0.3; 

%%
num_views = length(X);%The number of views
numCluster = length(unique(truth));%The number of classes
nSmp = length(truth);%The number of samples
dim = zeros(num_views,1);%dim: store feature dimension of each view
D = cell(1,num_views);S = cell(1,num_views);%D: dissimilarity matrix; S: similarity matrix

%% Check dimensions
for v = 1:num_views
    if size(X{v},2)~=nSmp
        X{v} = X{v}';
    end
    dim(v) = size(X{v},1);
    
    X{v} = X{v}./(ones(size(X{v},1),1)*sqrt(sum(X{v}.^2,1))); % Normalize and standardize the data.
    X{v} = full(X{v});
    
    S{v} = constructW_PKN(X{v},k,1);D{v} = 1./(S{v}+1e-15);% Get dissimilarity & similarity matrix
    D{v} = D{v}-diag(diag(D{v}));
end

%% 
maxIter = 50;% maximum number of iterations
ep = 1e-5;% convergence threshold

%% Compute Laplacian matrix for each view
Laplacian = cell(1, num_views);
for v = 1:num_views
    D_degree = diag(sum(S{v}, 2));
    Laplacian_v = D_degree - S{v};
    Laplacian{v} = Laplacian_v;
end

%% Run it 10 times and take the average
iter = 10 ; 
tempACC = zeros(1, iter);
tempNMI = zeros(1, iter);
tempPurity = zeros(1, iter);
tempARI = zeros(1, iter);
tempFscore = zeros(1, iter);
tempPrecision = zeros(1, iter);
tempRecall = zeros(1, iter);
tempTime = zeros(1, iter);

for i=1:iter
    t1 = clock;
    
    [L,L_views,P,w,obj,con,L_minus] = LRTDMVC(D,numCluster,lambda,ep,maxIter,reg_param ,Laplacian);


    %% Perform three-way decision
    [max_prob_global, idx_global] = max(L, [], 2); % Get the maximum probability and its class from global clustering result F
    max_prob_view = cell(1, num_views);
    idx_view = cell(1, num_views);
    for v = 1:num_views
        [max_prob_view{v}, idx_view{v}] = max(L_views{v}, [], 2); %Get the maximum probability and its class from view-specific clustering result Fv
    end

    %% Three-way partition
    final_labels = zeros(nSmp, 1);
    certain_indices = find(max_prob_global >= threshold_high);
    boundary_indices = find(max_prob_global < threshold_high & max_prob_global >= threshold_low);
    uncertain_indices = find(max_prob_global < threshold_low);

    %% Three-way decision processing

    %% certain region
    final_labels(certain_indices) = idx_global(certain_indices); 


    %% boundary region
    if ~isempty(boundary_indices)
        L_samples = cell(1, nSmp);
        for j = 1:nSmp
            L_samples{j} = L(j, :);
        end
        L_views_samples = cell(num_views, nSmp);
        for v = 1:num_views
            for j = 1:nSmp
                L_views_samples{v, j} = L_views{v}(j, :);
            end
        end
        global_prob_top_candidates = cell(1, nSmp);
        for j = 1:nSmp
            [sorted_probs, sorted_idx] = sort(L(j, :), 'descend');
            top_n = min(3, numCluster);
            global_prob_top_candidates{j} = sorted_idx(1:top_n);
        end
        boundary_labels = process_boundary_samples(boundary_indices, L_views_samples, L_samples, ...
                                                               max_prob_global, idx_global, global_prob_top_candidates, ...
                                                               numCluster, num_views, threshold_high, threshold_low);
        final_labels(boundary_indices) = boundary_labels;
    end

    %% uncertain region
    if ~isempty(uncertain_indices)
        if ~exist('L_samples', 'var')
            L_samples = cell(1, nSmp);
            for j = 1:nSmp
                L_samples{j} = L(j, :);
            end
        end
        if ~exist('L_views_samples', 'var')
            L_views_samples = cell(num_views, nSmp);
            for v = 1:num_views
                for j = 1:nSmp
                    L_views_samples{v, j} = L_views{v}(j, :);
                end
            end
        end
        if ~exist('global_prob_top_candidates', 'var')
            global_prob_top_candidates = cell(1, nSmp);
            for j = 1:nSmp
                [sorted_probs, sorted_idx] = sort(L(j, :), 'descend');
                top_n = min(3, numCluster);
                global_prob_top_candidates{j} = sorted_idx(1:top_n);
            end
        end
        uncertain_labels = process_uncertain_samples(uncertain_indices, L_views_samples, L_samples, ...
                                                               max_prob_global, idx_global, global_prob_top_candidates, ...
                                                               numCluster, num_views, threshold_high, threshold_low);
        final_labels(uncertain_indices) = uncertain_labels;
    end
    
    if any(final_labels == 0)
        unlabeled_indices = find(final_labels == 0);
        final_labels(unlabeled_indices) = idx_global(unlabeled_indices);
    end

    %% Calculate the evaluation metrics
    label1 = final_labels;
    result = allClusteringMeasure(truth,label1);
    tempACC(i) = result(1);
    tempNMI(i) = result(2);
    tempPurity(i) = result(3);
    tempARI(i) = result(4);
    tempFscore(i) = result(5);
    tempPrecision(i) = result(6);
    tempRecall(i) = result(7);
    
    % Calculate the time consumption
    t2 = clock;
    tempTime(i) = etime(t2,t1);
    
    disp(['Experiment ', num2str(i), ' completed | ACC = ', num2str(tempACC(i)), ' | NMI = ', num2str(tempNMI(i))]);
end

%% Mean (Standard Deviation)
ACC = [mean(tempACC),std(tempACC)];
NMI = [mean(tempNMI),std(tempNMI)];
Purity = [mean(tempPurity),std(tempPurity)];
ARI = [mean(tempARI),std(tempARI)];
Fscore = [mean(tempFscore),std(tempFscore)];
Precision = [mean(tempPrecision),std(tempPrecision)];
Recall = [mean(tempRecall),std(tempRecall)];
Time = [mean(tempTime),std(tempTime)]; 

ACC = roundn(ACC,-4);
NMI = roundn(NMI,-4);
Purity = roundn(Purity,-4);
ARI = roundn(ARI,-4);
Fscore = roundn(Fscore,-4);
Precision = roundn(Precision,-4);
Recall = roundn(Recall,-4);
Time = roundn(Time,-4);

fprintf('ACC (Mean, Std): %.4f, %.4f\n', ACC(1), ACC(2));
fprintf('NMI (Mean, Std): %.4f, %.4f\n', NMI(1), NMI(2));
fprintf('Purity (Mean, Std): %.4f, %.4f\n', Purity(1), Purity(2));
fprintf('ARI (Mean, Std): %.4f, %.4f\n', ARI(1), ARI(2));
fprintf('F-score (Mean, Std): %.4f, %.4f\n', Fscore(1), Fscore(2));
fprintf('Precision (Mean, Std): %.4f, %.4f\n', Precision(1), Precision(2));
fprintf('Recall (Mean, Std): %.4f, %.4f\n', Recall(1), Recall(2));
fprintf('Time (Mean, Std): %.4f, %.4f sec\n', Time(1), Time(2));

toc;