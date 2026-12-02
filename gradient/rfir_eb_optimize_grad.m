function [hp, obj] = rfir_eb_optimize_grad(covariance, y, ratio, functionTolerance)
% Each bounded MultiStart local solve uses the exact objective gradient and Hessian.
% The original unbounded, derivative-free refinement is retained after MultiStart.
p = 5;
limits = 10 * ones(p, 1);
cachedX = [];
cachedF = [];
cachedG = [];
cachedH = [];
opts = optimoptions('fmincon', 'Algorithm', 'interior-point', ...
    'SpecifyObjectiveGradient', true, 'HessianFcn', @hessianAt, 'Display', 'off');
problem = createOptimProblem('fmincon', 'x0', rand(p,1), 'objective', @objectiveAt, ...
    'lb', -limits, 'ub', limits, 'options', opts);
ms = MultiStart('FunctionTolerance', functionTolerance, 'UseParallel', false, ...
    'StartPointsToRun', 'bounds', 'Display', 'off');
[hp, obj] = run(ms, problem, ratio * p);
if isempty(hp) || ~isfinite(obj)
    error('rfir_eb:OptimizationFailed', 'MultiStart found no finite marginal-likelihood solution.');
end
[refinedHp, refinedObj] = fminsearch(@(x) rfir_eb_marginal_grad(x, covariance, y), hp);
if isfinite(refinedObj) && refinedObj < obj
    hp = refinedHp;
    obj = refinedObj;
end

    function [f, g] = objectiveAt(x)
        if isequal(x, cachedX)
            f = cachedF;
            g = cachedG;
        elseif nargout < 2
            f = rfir_eb_marginal_grad(x, covariance, y);
        else
            % fmincon requests the Hessian at the same iterate via a separate callback.
            cacheDerivatives(x);
            f = cachedF;
            g = cachedG;
        end
    end

    function H = hessianAt(x, ~)
        % Only box constraints are present, so the Lagrangian and objective Hessians agree.
        if ~isequal(x, cachedX), cacheDerivatives(x); end
        H = cachedH;
    end

    function cacheDerivatives(x)
        [cachedF, cachedG, cachedH] = rfir_eb_marginal_grad(x, covariance, y);
        cachedX = x;
    end
end
