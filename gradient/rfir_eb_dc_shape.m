function K = rfir_eb_dc_shape(alpha, beta, distance, half_sum, order)
% DC kernel and exact derivatives with respect to log(alpha), log(beta).
% If p = -alpha*|i-j| and q = -beta*(i+j)/2, then
% d_alpha K = p*K and d_alpha_alpha K = (p^2+p)*K in log coordinates.
p = -alpha * distance;
q = -beta * half_sum;
K.v = exp(p + q);
K.d = cell(1, 2);
K.h = cell(2, 2);
if order >= 1
    K.d{1} = p .* K.v;
    K.d{2} = q .* K.v;
end
if order >= 2
    K.h{1, 1} = (p.^2 + p) .* K.v;
    K.h{1, 2} = p .* q .* K.v;
    K.h{2, 1} = K.h{1, 2};
    K.h{2, 2} = (q.^2 + q) .* K.v;
end
end
