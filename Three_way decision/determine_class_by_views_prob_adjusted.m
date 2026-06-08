function final_class = determine_class_by_views_prob_adjusted(view_prob_vectors, sample_prob_global, ...
                                                            global_decision, global_max_prob, top_candidates, ...
                                                            numCluster, num_views, threshold_high, threshold_low)
   
    sorted_global_probs = sort(sample_prob_global, 'descend');
    
    if length(sorted_global_probs) > 1 && (sorted_global_probs(1) - sorted_global_probs(2)) > 0.1
        [~, max_idx] = max(sample_prob_global);
        final_class = max_idx;
        return;
    end
    
    view_decisions = [];
    for v = 1:num_views
        % Call the probability-based single-view classification function
        view_decision = classify_by_single_view_prob_adjusted(view_prob_vectors{v}, ...
                                                            top_candidates, threshold_high, threshold_low);
        
        if view_decision > 0
            view_decisions = [view_decisions, view_decision];
        end
    end
    
    % Voting principle
    if ~isempty(view_decisions)
        final_class = mode(view_decisions);
    else
        % Fall back to the class corresponding to the global highest probability
        final_class = global_decision;
    end
    if ~ismember(final_class, top_candidates)
        final_class = global_decision;
    end
end