function [M, dM, d2M] = rfir_eb_cov_grad(G, T, x, order)
% Combine the unit-scale signal and transient covariances in log coordinates.
% x = [log(alpha); log(beta); log(c1); log(c2); log(noise variance)].
% An empty transient component disables it. Empty derivative cells denote zeros.
dM = [];
d2M = [];
signal = exp(x(3)) * G.v;
noise = exp(x(5)) * speye(size(signal, 1));
M = signal + noise;
hasTransient = ~isempty(T);
if hasTransient
    transient = exp(x(4)) * T.v;
    M = M + transient;
end
if order == 0, return, end

dM = cell(5, 1);
dM{3} = signal;
if hasTransient, dM{4} = transient; end
dM{5} = noise;
signalShape = cell(2, 1);
transientShape = cell(2, 1);
for i = 1:2
    signalShape{i} = exp(x(3)) * G.d{i};
    dM{i} = signalShape{i};
    if hasTransient
        transientShape{i} = exp(x(4)) * T.d{i};
        dM{i} = dM{i} + transientShape{i};
    end
end
if order == 1, return, end

d2M = cell(5);
for i = 1:2
    for j = i:2
        value = exp(x(3)) * G.h{i,j};
        if hasTransient, value = value + exp(x(4)) * T.h{i,j}; end
        d2M{i,j} = value;
        d2M{j,i} = value;
    end
    d2M{i,3} = signalShape{i};
    d2M{3,i} = signalShape{i};
    d2M{i,4} = transientShape{i};
    d2M{4,i} = transientShape{i};
end
for i = 3:5
    d2M{i,i} = dM{i};
end
end
