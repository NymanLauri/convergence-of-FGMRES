clear all
close all
clc

load('stagnating_system.mat');

maxit = 20;
nrmb = norm(b);
N = length(b);
m = 100; % inner iterations
mu = 0.55;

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

    if 1 - omega^2 <= 0
        omega = 1;
    else
        omega = mu/sqrt(1-omega^2);
    end

    % FGMRES residuals are monotonically non-increasing.
    % When the value for omega exceeds 1, the bound stagnates.
    new_bound = omega*theory_bound(end);
    theory_bound(end+1) = min(theory_bound(end), new_bound);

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
legend('FGMRES residual','theoretical bound', 'Location', 'southwest')
title('FGMRES with \mu = 0.55 (Stalling)')
shg

try
    data_to_export = [iters(:), residuals(:), theory_bound(:)];
    writematrix(data_to_export, 'fgmres_stalling_sharp.dat', 'Delimiter', 'tab');
catch ME
    disp('Failed to write .dat file for TikZ')
    disp(ME.message)
end
