function L = Update_L2(L_views, P, w)

    nSmp = size(L_views{1}, 1);          
    numCluster = size(L_views{1}, 2);   
    num_views = length(L_views);          
    eps = 1e-15;                       
    
    W = sum(w);
    if W < eps
        W = 1.0;
    end


    PL = zeros(numCluster, nSmp);
    for v = 1:num_views
        PL = PL + w(v) * P{v}' * L_views{v}';
    end

    L = zeros(nSmp, numCluster);  
    for i = 1:nSmp
        
        e_i = PL(:, i)';  % 1×c，tilde_e_i^T

        sum_ei = sum(e_i);
        mu = (2 * W - 2 * sum_ei) / numCluster;

        f_star = (e_i / W) + (mu*ones(1,numCluster) / (2 * W));  

f_proj = max(f_star, eps);
temperature = 0.5; 
f_proj = f_proj .^ (1/temperature);  

sum_proj = sum(f_proj);
if sum_proj < eps
    sum_proj = eps;
end
f_proj = f_proj / sum_proj;

        L(i, :) = f_proj;
    end
end