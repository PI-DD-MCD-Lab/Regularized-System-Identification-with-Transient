function [th, obj, hp, objective] = rfir_eb_fd_grad(kernel, data, pre_ind, configs)
% RFIR_EB_FD_GRAD Frequency-domain empirical Bayes with exact derivatives.
%   [TH, OBJ, HP] = RFIR_EB_FD_GRAD(KERNEL, DATA, PRE_IND, CONFIGS)
%   has the same interface as RFIR_EB_FD. KERNEL is 'DC', DATA is an
%   iddata object containing normalized DFT output/input samples, PRE_IND
%   contains prediction frequencies, and CONFIGS selects 'frf' or 'eir'.
%   HP contains [log(alpha), log(beta), log(c1), log(c2), log(sigma2)].
%   CONFIGS{3} sets starts per hyperparameter (default 5, giving 25 starts).
%   The optional fourth output evaluates [value, gradient, Hessian] = objective(x).
%
%   Covariance derivatives are analytic through second order. The FRF
%   formula is differentiated as a product/quotient of exponential factors;
%   the EIR formula differentiates the DC kernel before its linear FFT map.
%   The shared optimizer uses these derivatives for likelihood optimization.

narginchk(4, 4);
validateattributes(data, {'iddata'}, {});
validateattributes(pre_ind, {'numeric'}, {'vector', 'nonnegative'});
validateattributes(configs, {'cell'}, {'nonempty'});
kernel = validatestring(upper(kernel), {'DC'}); %#ok<NASGU>
config = validatestring(configs{1}, {'frf', 'eir'});
pre_ind = pre_ind(:);

y = pvget(data, 'OutputData');
u = pvget(data, 'InputData');
Yt = y{1};
Ut = u{1};
N = length(Yt);
Wf = (0:N-1) * (2*pi/N);
delta = Wf' - Wf;
UtUtH = Ut .* Ut';
vec = 1:N;
distance = abs(vec' - vec);
half_sum = (vec' + vec) / 2;
Phizero = [];
if strcmp(config, 'eir')
    time_input = ifft(Ut) * sqrt(N);
    Phizero = flipud(hankel(flip([0; time_input(1:end-1)]), zeros(N, 1)))';
    Phizero = Phizero(1:N, :)';
end

% Preserve the original frequency-domain MultiStart default and tolerance.
if numel(configs) < 3
    configs{3} = 5; % Default for existing two-entry configurations.
end
[hp, obj] = rfir_eb_optimize_grad(@covariance, Yt, configs{3}, 1e-6);
if nargout > 3, objective = @(x) rfir_eb_marginal_grad(x, @covariance, Yt); end
alpha = exp(hp(1));
beta = exp(hp(2));
c1 = exp(hp(3));
M = covariance(hp);
cholFactor = chol((M + M') / 2, 'lower');
weights = cholFactor' \ (cholFactor \ Yt);

% Preserve the prediction formulas while bounding temporary frequency grids.
% Contract input/DFT factors into a vector before evaluating kernel rows.
% expm1 avoids cancellation in the FRF kernel's 1-exp(-x) factors.
prediction_block_size = 256;
th = zeros(size(pre_ind), 'like', weights);
if strcmp(config, 'frf')
    prediction_weights = conj(Ut) .* weights;
    for first = 1:prediction_block_size:numel(pre_ind)
        rows = first:min(first + prediction_block_size - 1, numel(pre_ind));
        omega = pre_ind(rows);
        prediction_delta = omega - Wf;
        Pipre = exp(-beta - 1j*prediction_delta) ...
            .* (-expm1(-2*alpha - beta - 1j*prediction_delta)) ...
            ./ (-expm1(-beta - 1j*prediction_delta)) ...
            ./ (-expm1(-alpha - beta/2 - 1j*omega)) ...
            ./ (-expm1(-alpha - beta/2 + 1j*Wf));
        th(rows) = c1 * (Pipre * prediction_weights);
    end
else
    prediction_weights = Phizero' * (sqrt(N) * ifft(weights));
    for first = 1:prediction_block_size:numel(pre_ind)
        rows = first:min(first + prediction_block_size - 1, numel(pre_ind));
        Pipre = kdc_Gg(beta, alpha, pre_ind(rows), vec);
        th(rows) = c1 * (Pipre * prediction_weights);
    end
end

    function [cov, dCov, d2Cov] = covariance(loghp)
        order = min(nargout - 1, 2);
        a = exp(loghp(1));
        b = exp(loghp(2));
        if strcmp(config, 'frf')
            [G, T] = frf_components(a, b, Wf, delta, UtUtH, order);
        else
            [G, T] = eir_components(a, b, distance, half_sum, Phizero, order);
        end
        [cov, dCov, d2Cov] = rfir_eb_cov_grad(G, T, loghp, order);
    end
end

function [G, T] = frf_components(alpha, beta, Wf, delta, UtUtH, order)
T = rfir_eb_frf_shape(alpha, beta, Wf', Wf, order);
multiplier = UtUtH .* exp(-beta - 1j*delta);
G.v = multiplier .* T.v;
G.d = cell(2, 1);
G.h = cell(2, 2);
if order == 0
    return
end
G.d{1} = multiplier .* T.d{1};
G.d{2} = multiplier .* (T.d{2} - beta*T.v);
if order < 2
    return
end
G.h{1,1} = multiplier .* T.h{1,1};
G.h{1,2} = multiplier .* (T.h{1,2} - beta*T.d{1});
G.h{2,1} = G.h{1,2};
G.h{2,2} = multiplier .* (T.h{2,2} - 2*beta*T.d{2} ...
    + (beta^2-beta)*T.v);
end

function [G, T] = eir_components(alpha, beta, distance, half_sum, Phi, order)
% Differentiate the real DC kernel first, then apply the same congruence
% and unitary DFT covariance transforms as the original estimator.
K = rfir_eb_dc_shape(alpha, beta, distance, half_sum, order);
G = rfir_eb_map_shape(K, @(x) frequency_covariance(Phi * x * Phi'), order);
T = rfir_eb_map_shape(K, @frequency_covariance, order);
end

function value = frequency_covariance(value)
value = ifft(fft(value, [], 1), [], 2);
end

function Pipre = kdc_Gg(beta, alpha, omega, t_i)
% Original EIR cross-covariance, with its removable singularity resolved.
% Combining the first and third terms gives a finite geometric sum, whose
% limit is t_i when beta/2-alpha+i*omega is zero. Reverse the sum for a
% positive real exponent to avoid large intermediate exponential values.
gamma = beta/2 + 1j*omega;
delta1 = gamma - alpha;
delta2 = alpha + gamma;
outer = exp(-beta*t_i - 1j*omega.*t_i);
if beta/2 > alpha
    geometric = expm1(-delta1.*t_i) ./ expm1(-delta1);
    combined = exp((-beta/2-alpha)*t_i - delta1) .* geometric;
else
    geometric = expm1(delta1.*t_i) ./ expm1(delta1);
    geometric(delta1 == 0, :) = repmat(t_i, nnz(delta1 == 0), 1);
    combined = outer .* geometric;
end
Pipre = combined + outer ./ expm1(delta2);
end
