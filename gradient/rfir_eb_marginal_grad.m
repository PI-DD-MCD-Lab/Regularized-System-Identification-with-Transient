function [f, g, H] = rfir_eb_marginal_grad(x, covariance, y)
% Marginal objective y'*M^(-1)*y + log(det(M)) and its real log-parameter derivatives.
% The callback supplies Hermitian covariance derivatives. Empty cells are zeros.
% Compute only the requested order, so value-only line searches remain inexpensive.
f = Inf;
p = 5;
if ~isnumeric(x) || ~isreal(x) || ~isvector(x) || numel(x) ~= p
    error('rfir_eb:InvalidHyperparameters', 'Expected five real log-hyperparameters.');
end
if nargout > 1, g = nan(p, 1); end
if nargout > 2, H = nan(p); end
if any(~isfinite(x)) || any(~isfinite(exp(x))), return, end
if nargout < 2
    M = covariance(x);
elseif nargout == 2
    [M, dM] = covariance(x);
else
    [M, dM, d2M] = covariance(x);
end
if any(~isfinite(M(:))), return, end
[L, failure] = chol((M + M') / 2, 'lower');
if failure ~= 0, return, end
z = L \ y;
f = real(z' * z) + 2 * sum(log(diag(L)));
if nargout < 2, return, end

% P = M^(-1) - a*a', a = M^(-1)*y.  J_i = trace(P*M_i).
a = L' \ z;
inverseL = L \ eye(size(M, 1));
P = inverseL' * inverseL - a * a';
active = find(~cellfun(@isempty, dM));
g = zeros(p, 1);
for i = active(:).'
    g(i) = real(sum(conj(P) .* dM{i}, 'all'));
end
if nargout < 3, return, end

% B_i = L^(-1)*M_i*L^(-H). The second derivative is
% trace(P*M_ij) - trace(B_i*B_j) + 2*real((B_i*z)'*(B_j*z)).
B = cell(p, 1);
V = zeros(numel(y), p, 'like', M);
for i = active(:).'
    if i == 5  % M_5 = noise variance times the identity.
        B{i} = full(dM{i}(1,1)) * (inverseL * inverseL');
    else
        B{i} = (L \ dM{i}) / L';
    end
    B{i} = (B{i} + B{i}') / 2;
    V(:,i) = B{i} * z;
end
H = 2 * real(V' * V);
for i = active(:).'
    for j = active(active >= i).'
        value = H(i,j) - real(sum(conj(B{i}) .* B{j}, 'all'));
        if ~isempty(d2M{i,j})
            value = value + real(sum(conj(P) .* d2M{i,j}, 'all'));
        end
        H(i,j) = value;
        H(j,i) = value;
    end
end
end
