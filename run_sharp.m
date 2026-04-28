clear all
close all
clc

load('sharp_system.mat');

maxit = 20;
nrmb = norm(b);
N = length(b);
m = 100; % inner iterations
mu = 0.50;

% FGMRES initialization
V = zeros(N,maxit+1);
Z = zeros(N,maxit);
H = zeros(maxit+1,maxit);
V(:,1) = b/norm(b);
residuals = zeros(1,maxit+1);
residuals(1) = nrmb;

theory_bound = [norm(b)];
omega = 0;

% FGMRES loop
fprintf('\n--- FGMRES ---\n');
for j = 1:maxit

    fprintf('  FGMRES iteration = %d\n', j)

    rhs = V(:,j);
    [z, inner_res] = stdgmres(A, rhs, m, mu);
    Z(:,j) = z;
    w = A * z;

    fprintf('  inner problem res= %5.3e\n', inner_res)

    omega = mu/sqrt(1-omega^2);
    theory_bound(end+1) = omega*theory_bound(end);

    for i = 1:j
        H(i,j) = V(:,i)'*w;
        w = w - V(:,i)*H(i,j);
    end

    H(j+1,j) = norm(w);
    V(:,j+1) = w/(H(j+1,j) + eps);

    y = H(1:j+1,1:j)\(nrmb*eye(j+1,1));
    x = Z(:,1:j)*y;

    residuals(j+1) = norm(b - A * x);
    fprintf('  FGMRES residual  = %5.3e\n', residuals(j+1))
end

iters = 0:maxit;

figure(1)

semilogy(iters,residuals,'b-s','LineWidth',2,'MarkerSize',8), hold on
semilogy(iters,theory_bound,'r--o','LineWidth',2,'MarkerSize',6)
legend('FGMRES residual','theoretical bound')
shg

try
    data_to_export = [iters(:), residuals(:), theory_bound(:)];
    writematrix(data_to_export, 'fgmres_stalling_sharp.dat', 'Delimiter', 'tab');
catch ME
    disp('Failed to write .dat file for TikZ')
    disp(ME.message)
end
