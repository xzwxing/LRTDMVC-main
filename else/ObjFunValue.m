function obj = ObjFunValue(w,D,L_views,P,L,lambda)

num_views = length(w);
obj1 = zeros(1,num_views);obj2 = zeros(1,num_views);
for v = 1:num_views
   obj1(v) = sum(sum((L_views{v}*L_views{v}').*D{v}));
   obj2(v) = w(v)*norm(L_views{v}'-P{v}*L','fro')^2;
end
obj = sum(obj1)+lambda*sum(obj2);

end