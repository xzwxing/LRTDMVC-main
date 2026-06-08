function L = Initial_L(nSmp,numCluster)

% % Generate random matrix with row sum = 1
L = rand(nSmp, numCluster);
L = L ./ sum(L, 2); 

end