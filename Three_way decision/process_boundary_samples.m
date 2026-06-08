function boundary_labels = process_boundary_samples(indices, L_views_samples, L_samples, ...
                                                                max_prob_global, idx_global, global_prob_top_candidates, ...
                                                                numCluster, num_views, threshold_high, threshold_low)
    % Input：
    %   indices: Sample indices to be processed
    %   L_views_samples: Cell array, L_views_samples{v, i} represents the probability distribution of the i-th sample in the v-th view
    %   L_samples: Cell array, L_samples{i} represents the global probability distribution of the i-th sample
    %   max_prob_global: Global maximum probability vector
    %   idx_global: Classes corresponding to global maximum probabilities
    %   global_prob_top_candidates: Cell array, top candidate classes of global probabilities for each sample
    % Output：
    %   boundary_labels: Processed labels
    
    n_boundary = length(indices);
    boundary_labels = zeros(n_boundary, 1);
    
    for i = 1:n_boundary
        sample_idx = indices(i);
        
        % Obtain the probability vectors of samples in each view
        view_prob_vectors = cell(1, num_views);
        for v = 1:num_views
            view_prob_vectors{v} = L_views_samples{v, sample_idx};
        end
        
        % Obtain the global probability distribution of the sample
        sample_prob_global = L_samples{sample_idx};
        
        % Obtain the candidate classes of the sample (sorted by global probability)
        top_candidates = global_prob_top_candidates{sample_idx};
        
        % determine class by views prob adjusted
        final_decision = determine_class_by_views_prob_adjusted(view_prob_vectors, sample_prob_global, ...
                                                              idx_global(sample_idx), max_prob_global(sample_idx), ...
                                                              top_candidates, numCluster, num_views, threshold_high, threshold_low);
        boundary_labels(i) = final_decision;
    end
end