function [th, obj, hp, objective] = rfir_eb_td_grad(kernel, data, pre_ind, configs)
%RFIR_EB_TD_GRAD Time-domain empirical Bayes with exact derivatives.
%   Same inputs, outputs and DC-kernel configurations as RFIR_EB_TD.
%   The covariance gradient and Hessian are with respect to
%   [log(alpha), log(beta), log(c1), log(c2), log(sigma2)].
%   CONFIGS{3} sets starts per hyperparameter (default 5, giving 25 starts).
%   The optional fourth output evaluates [value, gradient, Hessian] = objective(x).

narginchk(4, 4);
validateattributes(data, {'iddata'}, {});
validateattributes(pre_ind, {'numeric'}, {'vector', 'nonnegative'});
pre_ind = pre_ind(:);
kernel = upper(kernel);
validatestring(kernel, {'DC'});
validateattributes(configs, {'cell'}, {});

y = pvget(data, 'OutputData');
u = pvget(data, 'InputData');
y = y{1};
u = u{1};
mode = string(configs{1});
switch mode
    case "frf"
        Phi = circulant(flip(u)');
        Yt = y;
    case {"eir", "eir-no-t"}
        N = length(y);
        Phi = flipud(hankel(flip([0; u(1:end-1)]), zeros(length(u), 1)))';
        Phi = Phi(1:N, :)';
        Yt = y;
    case "cut"
        n = configs{2};
        Yt = y((n+1):end);
        N = length(Yt);
        Phi_full = flipud(hankel(flip([0; u(1:end-1)]), zeros(length(u), 1)))';
        Phi = Phi_full(1:n, (n+1):(n+N))';
    otherwise
        error('rfir_eb_td_grad:UnsupportedConfiguration', ...
            'Unsupported configuration: %s.', mode);
end

N = length(Yt);
if mode == "cut"
    vec = 1:configs{2};
else
    vec = 1:N;
end
sum_half = (vec' + vec) / 2;
distance = abs(vec' - vec);
if mode == "frf"
    w = (0:N-1) * (2*pi/N);
end

if numel(configs) < 3
    configs{3} = 5; % Default for existing two-entry configurations.
end
[hp, obj] = rfir_eb_optimize_grad(@covariance, Yt, configs{3}, 1e-10);
if nargout > 3, objective = @(x) rfir_eb_marginal_grad(x, @covariance, Yt); end

% Predict from exactly the hyperparameters selected by the optimizer.
alpha = exp(hp(1));
beta = exp(hp(2));
if mode == "frf"
    Pipre = kdc_ggp(pre_ind, vec, beta, alpha, N);
    if any(isnan(Pipre(:)))
        Pipre = zeros(length(pre_ind), N);
        for offset = 0:N:(100*N)
            Pipre = Pipre + kdc(pre_ind, vec + offset, beta, alpha);
        end
    end
else
    % In the original truncated-EIR model, only the training covariance is
    % truncated. Preserve its untruncated prediction cross-covariance.
    Pipre = kdc(pre_ind, vec, beta, alpha);
end
M = covariance(hp);
L = chol((M + M') / 2, 'lower');
a = L' \ (L \ Yt);
th = exp(hp(3)) * Pipre * Phi' * a;

    function [M, dM, d2M] = covariance(loghp)
        order = nargout - 1;
        if mode == "frf"
            [K, T] = periodic_components(loghp, sum_half, distance, ...
                w, N, order);
        else
            K = rfir_eb_dc_shape(exp(loghp(1)), exp(loghp(2)), ...
                distance, sum_half, order);
            if mode == "eir"
                if ~strcmp(configs{2}, "off")
                    K = truncate_component(K, configs{2}, order);
                end
                T = K;
            else
                T = [];
            end
        end
        G = rfir_eb_map_shape(K, @(x) Phi * x * Phi', order);
        [M, dM, d2M] = rfir_eb_cov_grad(G, T, loghp, order);
    end
end

function [K, T] = periodic_components(loghp, sum_half, distance, w, N, order)
alpha = exp(loghp(1));
beta = exp(loghp(2));
x = N * beta;
ya = N * alpha;
yb = N * beta / 2;
y = ya + yb;
dx = -expm1(-x);
dy = -expm1(-y);

% Combine each numerator's exponents before evaluation: all exponents are
% nonpositive, even when alpha/beta are large. The scalar denominator's
% logarithmic derivatives then apply to both terms.
pa = -alpha * distance;
qa = -beta * sum_half;
pb = -alpha * (N - distance);
qb = -beta * (sum_half + N/2);
A = exp(pa + qa) / dx / dy;
B = exp(pb + qb) / dx / dy;
K.v = A + B;
K.d = cell(1, 2);
K.h = cell(2, 2);
if order >= 1
    rx = exp(-x) / dx;
    ry = exp(-y) / dy;
    l1 = -ry * ya;
    l2 = -rx * x - ry * yb;
    a1 = pa + l1;
    a2 = qa + l2;
    b1 = pb + l1;
    b2 = qb + l2;
    K.d{1} = A .* a1 + B .* b1;
    K.d{2} = A .* a2 + B .* b2;
end
if order >= 2
    l11 = -ry * ya + ry * (1 + ry) * ya^2;
    l22 = -rx * x + rx * (1 + rx) * x^2 - ry * yb + ...
        ry * (1 + ry) * yb^2;
    l12 = ry * (1 + ry) * ya * yb;
    K.h{1, 1} = A .* (a1.^2 + pa + l11) + ...
        B .* (b1.^2 + pb + l11);
    K.h{1, 2} = A .* (a1 .* a2 + l12) + ...
        B .* (b1 .* b2 + l12);
    K.h{2, 1} = K.h{1, 2};
    K.h{2, 2} = A .* (a2.^2 + qa + l22) + ...
        B .* (b2.^2 + qb + l22);
end
F = rfir_eb_frf_shape(alpha, beta, w', w, order);
T = rfir_eb_map_shape(F, @(z) real(fft(ifft(z, [], 1), [], 2)), order);
end

function K = truncate_component(K, cutoff, order)
K.v(cutoff:end, :) = 0;
K.v(:, cutoff:end) = 0;
if order >= 1
    for j = 1:2
        K.d{j}(cutoff:end, :) = 0;
        K.d{j}(:, cutoff:end) = 0;
    end
end
if order >= 2
    for j = 1:2
        for k = j:2
            K.h{j, k}(cutoff:end, :) = 0;
            K.h{j, k}(:, cutoff:end) = 0;
            K.h{k, j} = K.h{j, k};
        end
    end
end
end

function C = circulant(vec)
% The direction=1 construction used by RFIR_EB_TD.
n = length(vec);
if n == 1
    C = vec;
    return;
end
if isrow(vec)
    rind = 1:n;
    cind = n + 2 - rind';
    cind(cind == n+1) = 1;
else
    cind = (1:n)';
    rind = n + 2 - cind';
    rind(rind == n+1) = 1;
end
C = vec(toeplitz(cind, rind));
end

function Pi = kdc_ggp(tau, taup, beta, alpha, N)
% Retain the original prediction formula and its caller's fallback sum.
Pi = exp(-beta/2*(tau+taup)) .* exp(-alpha*(taup-tau)) ./ ...
    (exp(N*(beta/2+alpha))-1) + ...
    exp(-beta/2*(tau+taup)-alpha*abs(tau-taup));
end

function Pi = kdc(tau, taup, beta, alpha)
Pi = exp(-beta/2*(tau+taup)-alpha*abs(tau-taup));
end
