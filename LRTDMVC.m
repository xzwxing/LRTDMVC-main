function [L,L_views,P,w,obj,con,L_minus] = LRTDMVC(D,numCluster,lambda,ep,maxIter,reg_param,Laplacian)

num_views = length(D);  
nSmp = size(D{1},2);    

%% Initialize the global clustering result F and view-specific clustering result Fv with row sum = 1.
L = Initial_L(nSmp,numCluster);
L_views = cell(1,num_views);
for v = 1:num_views
    L_views{v} = L; 
end

w = ones(1,num_views)/num_views;% Initialize the view weights uniformly.
P = cell(1,num_views);%Initialize the projection matrix.

Iter = 1;
obj = [];  
L_minus = [];

while Iter<=maxIter 
    L_old = L; 
    
    for v = 1:num_views
        P{v} = Update_Pv(L,L_views{v});  % Update P{v}
        L_views{v} = Update_Lv2(w(v),D{v},lambda,P{v},L,L_views{v}, reg_param, Laplacian{v}); % Update F{v}
    end
    
        L = Update_L2(L_views,P,w); % Update F
    
    for v = 1:num_views
        w(v) = 1/(2*norm(L_views{v}'-P{v}*L','fro')+1e-15); % Update w_v
    end
    

    L_minus(Iter) = sum(sum(abs(L-L_old)))/2;
    obj(Iter) = ObjFunValue(w,D,L_views,P,L,lambda);
    con = 1;
    
    disp(['Iteration ', num2str(Iter), ' completed, con=', num2str(L_minus(Iter)), '.'])
    
    if L_minus(Iter)<ep
        break;
    end
    
    Iter = Iter+1;
end

end