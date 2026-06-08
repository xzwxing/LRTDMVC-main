function decision = classify_by_single_view_prob_adjusted(prob_vector, top_candidates, threshold_high, threshold_low)
    
    [max_prob, idx_max] = max(prob_vector); % Obtain the maximum probability and its corresponding class of the current sample under this view
    
    %% Perform three-way decision within a single view
    if max_prob >= threshold_high % Single-view certain region: directly take the class with the maximum probability
        decision = idx_max;

    elseif max_prob >= threshold_low % Single-view boundary region
        if ismember(idx_max, top_candidates)
            decision = idx_max;
        else
            decision = 0;
        end

    else % Single-view uncertain region
        decision = 0;
    end
    
    if ~ismember(decision, top_candidates) %Ensure that the decision falls within the range of candidate classes
        decision = 0;
    end
end