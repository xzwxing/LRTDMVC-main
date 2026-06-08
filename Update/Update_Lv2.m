function Lv = Update_Lv2(wv, Dv, lambda, Pv, L, Lv, reg_param, Laplacian_v)

    nSmp = size(Dv, 1);        
    numCluster = size(L, 2);   
    eps = 1e-15;                 
    alpha = 1 / (1 + eps);      
    D = (Dv + Dv') / 2;         
    D_ii = diag(D);             
    
    Laplacian_v = (Laplacian_v + Laplacian_v') / 2;
    Laplacian_ii = diag(Laplacian_v);  

    for i = 1:nSmp

        sum_term = zeros(1, numCluster);
        for j = 1:nSmp
            if i ~= j
                sum_term = sum_term + Lv(j, :) * D(i, j);
            end
        end

        proj_term = -lambda * wv * (L(i, :) * Pv');

        laplacian_term = zeros(1, numCluster);
        for j = 1:nSmp
            if i ~= j
                laplacian_term = laplacian_term + reg_param * Laplacian_v(i, j) * Lv(j, :);
            end
        end

        beta =2 * (sum_term + proj_term + laplacian_term);
        quad_coeff = alpha + lambda * wv + reg_param * Laplacian_ii(i);
        mu = (2 * quad_coeff + sum(beta)) / numCluster;

        f_star = (mu*ones(1,numCluster) - beta') / (2 * quad_coeff); 

        f_proj = max(f_star, eps);              
        temperature = 0.5;                     
        f_proj = f_proj .^ (1 / temperature);  
        f_proj = f_proj / sum(f_proj);          

        Lv(i, :) = f_proj;
    end
end