% kernel-based regularization method for both DT impulse response and
% frequency response function
% 
% The key features: 1. the nonparametric transient (initial condition) is
% estimated 2. the time domain and frequency domain estimates are dual (via
% Fourier transform)
%
% More details can refer to a preprint paper submmited to TAC
%   Xiaozhu Fang, Yu Xu, Tianshi Chen. Duality of Time and Frequency Domain
%   Kernel-Based Regularized  System Identification
%
% @ Xiaozhu Fang 2025/11/17

% More efficienct codes with matrix approxiamtion can refer to Xuyu's codes

%% Initialization
clear; clc; close all;
configs{3} = 5; % MultiStart runs per hyperparameter (5 gives 25 starts).
maxWorkers = 4; % Maximum simultaneous systems. Set to 0 to run on the client.
num_iters = 2500;
n = 125;
databank = {'s1d1star','s1d2star','s2d1star','s2d2star'};

repoDir = fileparts(mfilename('fullpath'));
gradientDir = fullfile(repoDir,'gradient');
optimizer = dir(fullfile(gradientDir,'rfir_eb_optimize_grad.m'));
if isempty(optimizer) || optimizer.bytes == 0
    error('Copy the complete gradient folder next to Automatica_gra_main.m. The optimizer is missing or empty.');
end
addpath(repoDir,gradientDir);
data_paths = {
    fullfile(repoDir,'raw_data')
    pwd
    'D:\report\review\TSKernelDesign'
    '/home/xiaozhufang/Matlab/TSKernelDesign'
    '/home/fangxiaozhu/Matlab/TSKernelDesign'
    '/home/fangxiaozhu/Matlab/TSKernelDesign/gradient'
};
inputs = strcat(databank,'.mat');
idx = find(cellfun(@(p) all(isfile(fullfile(p,inputs))), data_paths),1);
if isempty(idx)
    error('Set data_paths to the directory containing %s.', strjoin(inputs,', '));
end
dataDir = data_paths{idx};
resultDir = fullfile(dataDir,'gradient_results',sprintf('ratio_%g',configs{3}));
if ~isfolder(resultDir), mkdir(resultDir); end
algorithm = {
    {'DC', {"frf","off",configs{3}}, 'fd'}
    {'DC', {"eir","off",configs{3}}, 'fd'}
    {'DC', {"frf","off",configs{3}}, 'td'}
    {'DC', {"eir","off",configs{3}}, 'td'}
    {'DC', {"eir-no-t","off",configs{3}}, 'td'}
    {'DC', {"eir",125,configs{3}}, 'td'}
    {'DC', {"cut",125,configs{3}}, 'td'}
    {'DC', {"cut",125}, 'pem'}
};
pool = [];
ownsPool = false;
needPoolSetup = true;

%% Main processing
for ibank = 1:numel(databank)
    bank = databank{ibank};
    input = fullfile(dataDir,[bank '.mat']);
    N = 375;
    if bank(4) == '1', N = 500; end
    cpDir = fullfile(resultDir,[bank '_checkpoints']);
    if ~isfolder(cpDir), mkdir(cpDir); end
    info = dir(input);
    settings = struct('bank',bank,'bytes',info.bytes,'modified',info.datenum, ...
        'N',N,'n',n,'algorithm',{algorithm});
    manifest = fullfile(cpDir,'settings.mat');
    if isfile(manifest)
        saved = load(manifest,'settings');
        if ~isequaln(saved.settings,settings)
            error('Input data or estimator settings changed. Choose a fresh resultDir for %s.',bank);
        end
    else
        atomic_save(manifest,struct('settings',settings));
    end
    files = arrayfun(@(i) fullfile(cpDir,sprintf('system_%04d.mat',i)), ...
        (1:num_iters)','UniformOutput',false);
    pending = find(~isfile(files));
    fprintf('%s: %d/%d systems already saved.\n',bank,num_iters-numel(pending),num_iters);
    if ~isempty(pending)
        data = load(input,'sys','dat');
        assert(numel(data.sys)>=num_iters && numel(data.dat)>=num_iters, ...
            'Input bank %s contains fewer than %d systems or records.',bank,num_iters);
        if needPoolSetup
            [pool,ownsPool] = open_pool(maxWorkers,repoDir,gradientDir);
            needPoolSetup = false;
        end
        if ~isempty(pool)
            try
                run_parallel(pool,min(maxWorkers,pool.NumWorkers),pending,files,data,bank,N,n,algorithm);
            catch err
                if strcmp(err.identifier,'Automatica:SaveFailed'), rethrow(err); end
                warning('Automatica:ParallelFailure', ...
                    '%s\nContinuing unfinished systems on the client.',getReport(err,'extended','hyperlinks','off'));
                release_pool(pool,ownsPool);
                pool = [];
            end
        end
        % Also used if the pool is unavailable or a worker exits mid-bank.
        for ii = reshape(find(~isfile(files)),1,[])
            r = fit_system(data.sys{ii},data.dat{ii},bank,ii,N,n,algorithm);
            atomic_save(files{ii},r);
            fprintf('%s: saved system %d (client).\n',bank,ii);
        end
        clear data
    end
    [gFIT,yFIT,GINF,OBJ,HP] = deal(cell(num_iters,1));
    for ii = 1:num_iters
        r = load(files{ii});
        gFIT{ii}=r.gfit; yFIT{ii}=r.yfit; GINF{ii}=r.Ginf; OBJ{ii}=r.obj; HP{ii}=r.hp;
    end
    results = struct('gFIT',{gFIT},'yFIT',{yFIT},'GINF',{GINF}, ...
        'OBJ',{OBJ},'HP',{HP},'algorithm',{algorithm});
    atomic_save(fullfile(resultDir,['Dataset_TAC2025_' bank '.mat']),results);
end
release_pool(pool,ownsPool);

function [pool,owned] = open_pool(maxWorkers,repoDir,gradientDir)
pool = [];
owned = false;
validateattributes(maxWorkers,{'numeric'},{'scalar','integer','nonnegative','finite'});
if maxWorkers==0, return; end
try
    pool = gcp('nocreate');
    if isempty(pool)
        c = parcluster('local');
        pool = parpool(c,min(c.NumWorkers,maxWorkers),'SpmdEnabled',false);
        owned = true;
    end
    src = dir(fullfile(gradientDir,'*.m'));
    files = [{fullfile(repoDir,'Automatica_gra_main.m')},fullfile(gradientDir,{src.name})];
    addAttachedFiles(pool,files);
    updateAttachedFiles(pool);
catch err
    warning('Automatica:PoolSetup','%s\nRunning on the client.',getReport(err,'extended','hyperlinks','off'));
    release_pool(pool,owned);
    pool = [];
end
end

function release_pool(pool,owned)
if owned && ~isempty(pool) && isvalid(pool)
    try
        delete(pool);
    catch err
        warning('Automatica:PoolCleanup','%s',err.message);
    end
end
end

function run_parallel(pool,workers,pending,files,data,bank,N,n,algorithm)
% Keep at most one system per active worker. Only the client writes results.
futures = parallel.FevalFuture.empty;
ids = [];
next = 1;
try
    while next <= numel(pending) || ~isempty(futures)
        while next <= numel(pending) && numel(futures) < workers
            ii = pending(next);
            futures(end+1) = parfeval(pool,@fit_system,1,data.sys{ii},data.dat{ii},bank,ii,N,n,algorithm);
            ids(end+1) = ii;
            next = next + 1;
        end
        [slot,r] = fetchNext(futures);
        ii = ids(slot);
        atomic_save(files{ii},r);
        fprintf('%s: saved system %d (worker).\n',bank,ii);
        futures(slot) = [];
        ids(slot) = [];
    end
catch err
    % Cancel only work submitted by this driver. A dead pool may reject cancellation.
    try
        cancel(futures);
    catch cancelErr
        warning('Automatica:CancelFailed','%s',cancelErr.message);
    end
    rethrow(err);
end
end

function r = fit_system(sysEntry,dataEntry,bank,ii,N,n,algorithm)
try
    upre = randn(50*n,1);
    [mt,z] = prepare_data(sysEntry,dataEntry);
    z = z((end-N+1):end);
    [Y,U,~,we] = compute_spectral_components(z,n);
    [th,obj,hp,ypre,TFpre] = estimate_models(z,Y,U,we,n,upre,algorithm);
    [gfit,yfit,Ginf] = calculate_metrics(mt,th,ypre,TFpre,n,we,upre);
    r = struct('gfit',gfit,'yfit',yfit,'Ginf',Ginf,'obj',{obj},'hp',{hp});
catch err
    throw(addCause(MException('Automatica:SystemFit','%s system %d failed.',bank,ii),err));
end
end

function atomic_save(path,values)
% Rename only fully written files on the same filesystem.
tmp = [tempname(fileparts(path)) '.mat'];
try
    save(tmp,'-struct','values');
    [ok,msg] = movefile(tmp,path,'f');
    if ~ok, error('%s',msg); end
catch err
    if isfile(tmp), delete(tmp); end
    throw(addCause(MException('Automatica:SaveFailed','Could not save %s.',path),err));
end
end

%% Helper functions
function [mt, z] = prepare_data(sys_entry, data_entry)
mt = sys_entry;
mt.Ts = 1;
z = data_entry(1:end);
end

function [Y, U, w, we] = compute_spectral_components(z, n_points)
N = length(z.u);
w = 2*pi*(0:N-1)'/N;        % w: training frequency bins
we = 2*pi*(0:(50*n_points-1))'/(50*n_points);        % we: predicted frequency bins

U = fft(z.u)/sqrt(N);  % here we normalize the U and Y to avoid the numerical issue, this will not affect the estimate
Y = fft(z.y)/sqrt(N);  
end

function [th_all, obj_all, hp_all, ypre_all, TFpre_all] = estimate_models(z, Y, U, we, n, upre, algorithm)


num_configs = size(algorithm, 1);
[th_all, obj_all, hp_all] = deal(cell(num_configs, 1));
[ypre_all, TFpre_all] = deal(zeros(50*n, num_configs));

        ratio_yu = std(z.y)/std(z.u);
        z.y= z.y/ratio_yu;
        Y= Y/ratio_yu;
% ratio_yu = std(z.y) / std(z.u);
% z.u = z.u / std(z.u);
% z.y = z.y / std(z.y);
% U = U / std(z.u);  
% Y = Y / std(z.y);  

% we normalize the data, and denormalize the estiamte. The normalization is essential to find proper range of the scaling hyperparameters. 
% This operation can be regard as a part of estimation algorithms and put into each subfunctions.   
for c_idx = 1:num_configs
    kernel = algorithm{c_idx,:}{1};
    configs = algorithm{c_idx,:}{2};
    domain = algorithm{c_idx,:}{3};
    % Model estimation
    switch domain
        case 'fd'
            [fh, obj, hp] = rfir_eb_fd_grad(kernel, iddata(Y, U, 1), we, configs);
            th = ifft(fh, 'symmetric'); % impulse response g(0) to g(n-1)
        case 'td'
            [th, obj, hp] = rfir_eb_td_grad(kernel, z, 1:(n-1), configs);
            th = [0; th]; % impulse response  g(0) to g(n-1), where g(0)=0
        case 'pem'
            sysest=  tfest(z, n4sid(z,'best',  n4sidOptions('Focus','simulation'))) ;
            th = lsim(sysest, [1,zeros(1,n-1)]);
            obj=nan;
            hp=nan;
        case 'pw'
            [th, obj, hp] = rfir_eb_td_grad(kernel, [iddata(zeros(configs{2}-1,1),zeros(configs{2}-1,1)); z], 1:(n-1), configs);
            th = [0; th]; % impulse response  g(0) to g(n-1), where g(0)=0
    end
    
    % Store results
    th_all{c_idx} = th(1:n) * ratio_yu;
    obj_all{c_idx} = obj;
    hp_all{c_idx} = hp;
    
    % Simulation
    mpre = idpoly(1, th' * ratio_yu);
    ypre_all(:,c_idx) = lsim(mpre, upre);
    
    % Frequency response
    switch domain
        case 'fd'
            TFpre_all(:,c_idx) = fh*ratio_yu;
        case 'td'
            TFpre_all(:,c_idx) = squeeze(freqresp(mpre, we));
    end
end
end

function [gfit, yfit, Ginf] = calculate_metrics(mt, th, ypre, TFpre, n, we, upre)
% Time domain metrics
th0 = impulse(mt, 0:(n-1));
th= cell2mat(th');
gfit = 100 - 100*sqrt(sum((th0(1:125) - th(1:125,:)).^2) ./ sum((th0(1:125) - mean(th0(1:125))).^2));

% Simulation metrics
ytrue = sim(mt, upre);
ind_test = (49*n+1):50*n;
yfit = 100 - 100*sqrt(sum((ytrue(ind_test) - ypre(ind_test,:)).^2) ./ sum((ytrue(ind_test) - mean(ytrue(ind_test))).^2));

% Frequency domain metrics
TF0 = squeeze(freqresp(mt, we));
%Ginf = max(abs(TFpre - TF0)) ./ max(abs(TF0)) ;
Ginf = max(abs(TFpre - TF0)) ./ sqrt(sum(abs(TF0).^2)/ length(TF0)*2*pi) ;
end


