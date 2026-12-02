function S = rfir_eb_frf_shape(alpha, beta, w, wp, order)
% RFIR_EB_FRF_SHAPE DC transient frequency kernel and exact derivatives.
%   W is a column of row frequencies and WP a row of column frequencies.
%   S.v is the unscaled kernel. S.d and S.h contain its first and second
%   derivatives with respect to log(alpha), log(beta). ORDER is 0, 1, or 2.
%
%   The kernel is (1-exp(-2a-b-i*(w-wp))) divided by
%   (1-exp(-b-i*(w-wp)))(1-exp(-a-b/2-i*w))(1-exp(-a-b/2+i*wp)).
%   F_i/F factors are used directly, without taking a complex logarithm.

delta = w - wp;
[numerator, dn, hn] = exponential_factor(alpha, beta, 2, 1, delta, order);
[den0, d0, h0] = exponential_factor(alpha, beta, 0, 1, delta, order);
[den1, d1, h1] = exponential_factor(alpha, beta, 1, 0.5, w, order);
[den2, d2, h2] = exponential_factor(alpha, beta, 1, 0.5, -wp, order);
S.v = numerator ./ den0 ./ den1 ./ den2;
S.d = cell(2, 1);
S.h = cell(2, 2);
if order == 0
    return
end
log_d = cell(2, 1);
for i = 1:2
    log_d{i} = dn{i} - d0{i} - d1{i} - d2{i};
    S.d{i} = S.v .* log_d{i};
end
if order < 2
    return
end
for i = 1:2
    for j = i:2
        log_h = hn{i,j} - h0{i,j} - h1{i,j} - h2{i,j};
        S.h{i,j} = S.v .* (log_d{i} .* log_d{j} + log_h);
        S.h{j,i} = S.h{i,j};
    end
end
end

function [value, log_d, log_h] = exponential_factor(alpha, beta, ca, cb, phase, order)
% Exact derivatives of F=1-exp(-(ca*alpha+cb*beta+i*phase)) in log parameters.
% log_d = F_i/F, and log_h is its parameter derivative.
sa = ca * alpha;
sb = cb * beta;
exponent = -(sa + sb + 1j*phase);
value = -expm1(exponent);
log_d = cell(2, 1);
log_h = cell(2, 2);
if order == 0
    return
end
ratio = exp(exponent) ./ value;
log_d{1} = ratio .* sa;
log_d{2} = ratio .* sb;
if order < 2
    return
end
log_h{1,1} = ratio .* (sa - sa^2) - log_d{1}.^2;
log_h{2,2} = ratio .* (sb - sb^2) - log_d{2}.^2;
log_h{1,2} = -ratio .* sa .* sb - log_d{1} .* log_d{2};
log_h{2,1} = log_h{1,2};
end
