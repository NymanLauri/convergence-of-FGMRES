function [x, res] = stdgmres(A, b, m, mu)
% Standard GMRES implementation
% Solves A*x = b using GMRES with at most m iterations
% Stops when absolute residual is <= mu

if nargin < 4
    mu = 0;
end

beta = norm(b);
if beta <= mu
    x = zeros(size(b));
    res = beta;
    return;
end

V = zeros(length(b), m+1);
H = zeros(m+1, m);
V(:,1) = b / beta;

fprintf('  running stdgmres ')

for j = 1:m
    fprintf('.')

    w = A * V(:,j);

    for i = 1:j
        H(i,j) = V(:,i)' * w;
        w = w - H(i,j) * V(:,i);
    end

    H(j+1,j) = norm(w);

    % Compute y and check residual
    y = H(1:j+1, 1:j) \ (beta * eye(j+1, 1));
    res = norm(beta * eye(j+1, 1) - H(1:j+1, 1:j) * y);

    % Stop if tolerance met or exact breakdown (invariant subspace)
    if res <= mu || H(j+1,j) == 0
        break;
    end

    V(:,j+1) = w / H(j+1,j);
end
fprintf('\n')

if m > 0
    x = V(:,1:j) * y;
else
    x = zeros(size(b));
end

res = norm(b - A * x);

end
