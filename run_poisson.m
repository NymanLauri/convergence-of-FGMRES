clear all
close all
clc

% Load the linear system https://sparse.tamu.edu/FEMLAB/poisson3Db
load('poisson3Db.mat');
A = Problem.A;
b = Problem.b;
N = size(b,1);

mu = 1e-1;
max_inner_it = 2000;

maxit = 10;
nrmb = norm(b);
reltol = 1e-10;

% FGMRES initialization
V = zeros(N,maxit+1);
Z = zeros(N,maxit);
H = zeros(maxit+1,maxit);
V(:,1) = b/nrmb;
res_fgmres = zeros(1,maxit);

inner_solver = @(rhs) stdgmres(A, rhs, max_inner_it, mu);

theory_bound = [nrmb];
omega=0;

% FGMRES loop
for j = 1:maxit

    fprintf('  FGMRES iteration = %d\n', j)

    rhs = V(:,j);
    [z, inner_res] = inner_solver(rhs);

    omega = mu/sqrt(1-omega^2);
    theory_bound(end+1) = omega*theory_bound(end);

    Z(:,j) = z;
    w = A*z;

    fprintf('  inner problem res= %5.3e\n', inner_res)

    for i = 1:j
        H(i,j) = V(:,i)'*w;
        w = w - V(:,i)*H(i,j);
    end

    H(j+1,j) = norm(w);
    V(:,j+1) = w/H(j+1,j);

    y = H(1:j+1,1:j)\(nrmb*eye(j+1,1));
    x = Z(:,1:j)*y;

    res_fgmres(j) = norm(b - A*x);
    fprintf('  FGMRES residual = %5.3e\n', res_fgmres(j))

    if res_fgmres(j)/nrmb < reltol
        break
    end
end

res_fgmres = [nrmb, res_fgmres(1:j)];
theory_bound = theory_bound(1:j+1);
iters = 0:j;

figure(1)
semilogy(iters, res_fgmres, '-s', 'LineWidth', 2), hold on
semilogy(iters, theory_bound, '-s', 'LineWidth', 2)
legend('FGMRES residual', 'FGMRES bound')
title('FGMRES-GMRES on Poisson3D (\mu=0.1)')
shg

% Export data for LaTeX / TikZ
try
    data_to_export = [iters(:), res_fgmres(:), theory_bound(:)];
    writematrix(data_to_export, 'fgmres_results.dat', 'Delimiter', 'tab');
catch ME
    disp('Failed to write .dat file for TikZ')
    disp(ME.message)
end