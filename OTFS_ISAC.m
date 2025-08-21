% otfs_ISAC
% CSI已知，LS(ZF)均衡
% 感知

clc; clear; close all;

%% ============== 参数 ==============
M = 256;            % delay bins
N = 64;             % doppler bins
modSize = 4;        % QPSK
bitsPerSym = log2(modSize);
deltaf = 15e3 * 2^4;
T = 1 / deltaf;
cpSize = M/4;
cpDuration = cpSize / M * T;

c0 = physconst('LightSpeed');
fc = 30e9;
lambda_c = c0 / fc;

%% ============== 多目标配置 ==============
K = 3;
targetDistance = [30, 45, 62];
targetVelocity = [720/3.6, -360/3.6, 180/3.6];
targetDelay    = range2time(targetDistance, c0);
targetDoppler  = 2 * targetVelocity / lambda_c;

rng(2025);
targetCoefficient = exp(1j*2*pi*rand(K,1));

SNRdB = 20;   % 信噪比(dB)
SNR = 10^(SNRdB/10);

%% ============== 发射（OTFS） ==============
% 生成比特 (每行一个符号的 bit vector)
dataBits = randi([0 1], M*N, bitsPerSym);   % (M*N) x bitsPerSym

% 整数符号 (注意 bi2de 使用 'left-msb' 与下面 de2bi 匹配)
dataDe = bi2de(dataBits, 'left-msb');      % (M*N)x1
dataDe = reshape(dataDe, M, N);             % MxN

Xdd = qammod(dataDe, modSize, 'UnitAveragePower', true);  % MxN
txSymbolsVec = Xdd(:);

%% ============== 构造 h_dd（与接收一致） ==============
h_dd = zeros(M, N);
for kidx = 1:K
    d_bin = mod(round(targetDelay(kidx) / (T/M)), M);         % 0..M-1
    nu_bin = mod(round(targetDoppler(kidx) / (deltaf/N)), N); % 0..N-1
    h_dd(d_bin+1, nu_bin+1) = h_dd(d_bin+1, nu_bin+1) + targetCoefficient(kidx);
end

%% ============== 基于 DD 的信道生成接收符号 ==============
H2 = fft2(h_dd);
X2 = fft2(Xdd);
Y2_clean = H2 .* X2;
Ydd_clean = ifft2(Y2_clean);

% DD -> TF -> 时域 -> 串行 -> 加噪 -> 恢复到 DD
Ytf_clean = ISFFT(Ydd_clean, M, N);
txFrame_from_Y = ifft(Ytf_clean) * sqrt(M);
rxSignal_clean = reshape(txFrame_from_Y, [], 1);
rxSignal = awgn(rxSignal_clean, SNRdB, 'measured');

Ytf_rx = WignerTransform(rxSignal, M, N);  % 时域 -> TF
Ydd_rx = SFFT(Ytf_rx, M, N);
Ydd_rx = reshape(Ydd_rx, M, N);

%% ============== 感知（粗搜 + 精搜） ==============
ydd = Ydd_rx(:);
delayList   = (0:(M-1)) * T / M;
DopplerList = (-N/2:(N/2-1)) * deltaf / N;

profile = zeros(M,N);
for mm = 1:M
    for nn = 1:N
        ydd_p = OTFS_approximatedOutput(Xdd, T, delayList(mm), DopplerList(nn));
        profile(mm,nn) = abs(ydd_p' * ydd)^2;
    end
end

numPeaks = K; suppWindow = [5,3];
[peak_mn, peak_vals] = nms2d(profile, numPeaks, suppWindow);

phi = (sqrt(5)-1)/2;
estDelay = zeros(numPeaks,1);
estDoppl = zeros(numPeaks,1);
estAlpha = zeros(numPeaks,1);
for p = 1:numPeaks
    mi = peak_mn(p,1); ni = peak_mn(p,2);
    a1 = max(mi-2,1); b1 = min(mi,M);
    a2 = (ni - N/2 - 2); b2 = (ni - N/2);
    a1r = a1; b1r = b1; a2r = a2; b2r = b2;
    for iter = 1:60
        I1 = b1r - a1r; I2 = b2r - a2r;
        x1 = a1r + (1-phi)*I1; x2 = a1r + phi*I1;
        y1 = a2r + (1-phi)*I2; y2 = a2r + phi*I2;
        ydd_11 = OTFS_output(Xdd, T, x1*T/M, y1*deltaf/N);
        ydd_12 = OTFS_output(Xdd, T, x1*T/M, y2*deltaf/N);
        ydd_21 = OTFS_output(Xdd, T, x2*T/M, y1*deltaf/N);
        ydd_22 = OTFS_output(Xdd, T, x2*T/M, y2*deltaf/N);
        f11 = abs(ydd_11' * ydd)^2; f12 = abs(ydd_12' * ydd)^2;
        f21 = abs(ydd_21' * ydd)^2; f22 = abs(ydd_22' * ydd)^2;
        [~, fmax] = max([f11,f12,f21,f22]);
        switch fmax
            case 1, b1r = x2; b2r = y2;
            case 2, b1r = x2; a2r = y1;
            case 3, a1r = x1; b2r = y2;
            case 4, a1r = x1; a2r = y1;
        end
    end
    estDelay(p) = (a1r + b1r)/2 * T/M;
    estDoppl(p) = (a2r + b2r)/2 * deltaf/N;
    Hp = OTFS_output(Xdd, T, estDelay(p), estDoppl(p));
    estAlpha(p) = (Hp' * Hp) \ (Hp' * ydd);
end

estRange = estDelay * c0 / 2;
estVelocity = estDoppl * lambda_c / 2;

%% ============== 通信性能：均衡前（基线） ==============
rx_sym_vec = reshape(Ydd_rx, [], 1);    % received DD symbols as vector

% 符号判决（整数）
rxSymDe0 = qamdemod(rx_sym_vec, modSize, 'UnitAveragePower', true);  % integer symbols
SER0 = mean(rxSymDe0 ~= dataDe(:));

% 用整数符号统一构造发射/接收比特向量（保证顺序一致）
txBitsFromSymbols = de2bi(dataDe(:), bitsPerSym, 'left-msb'); % numSym x bitsPerSym
txBitsVec = txBitsFromSymbols(:);  % column-major flatten

rxBitsFromInts0 = de2bi(rxSymDe0, bitsPerSym, 'left-msb');    % numSym x bitsPerSym
rxBitsVec0 = rxBitsFromInts0(:);

[bitErr0, BER0] = biterr(txBitsVec, rxBitsVec0);

fprintf('\n===== 通信性能（未均衡） =====\n');
fprintf('SER0 = %.6f,  BER0 = %.6f  (bitErr=%d/%d)\n', SER0, BER0, bitErr0, numel(txBitsVec));

%% ============== 已知 CSI 的 LS(ZF) 均衡（2D-FFT 域） ==============
H2 = fft2(h_dd);
Y2_rx = fft2(Ydd_rx);

% 打印 H2 能量分布以便诊断
maskH = abs(H2) > 1e-12;

% LS / ZF: 逐点除法，并做阈值保护
epsH = 1e-9;
X2_hat = zeros(size(Y2_rx));
mask = abs(H2) > epsH;
X2_hat(mask) = Y2_rx(mask) ./ H2(mask);

Xeq_dd = ifft2(X2_hat);
rx_sym_eq = Xeq_dd(:);

% 符号层度量
rxSymDe1 = qamdemod(rx_sym_eq, modSize, 'UnitAveragePower', true);
SER1 = mean(rxSymDe1 ~= dataDe(:));

% 接收比特（通过整数->比特统一转换）
rxBitsFromInts1 = de2bi(rxSymDe1, bitsPerSym, 'left-msb');
rxBitsVec1 = rxBitsFromInts1(:);
[bitErr1, BER1] = biterr(txBitsVec, rxBitsVec1);

fprintf('\n===== 通信性能（LS/ZF 均衡, CSI 已知） =====\n');
fprintf('SER_LS = %.6f, BER_LS = %.6f  (bitErr=%d/%d)\n', SER1, BER1, bitErr1, numel(txBitsVec));


%% ============== 星座图显示 ==============
figure('Name','Constellations');
subplot(1,3,1);
plot(txSymbolsVec, 'x'); axis equal; grid on; title('发射理想符号');

subplot(1,3,2);
plot(rx_sym_vec, 'o'); axis equal; grid on; title(sprintf('接收 (未均衡) SNR=%.1f dB', SNRdB));

subplot(1,3,3);
plot(rx_sym_eq, 'o'); axis equal; grid on; title('均衡后 (LS/ZF)');

%% ============== 感知结果显示 ==============
disp('===== 多目标感知估计结果 =====');
for p = 1:numPeaks
    fprintf('目标 %d : R=%.2f m, v=%.2f m/s, |α|=%.2f\n', p, estRange(p), estVelocity(p), abs(estAlpha(p)));
end

% 可选对比（与最近的真实目标进行匹配，仅用于演示）
if ~isempty(targetDistance)
    fprintf('\n(与真实目标最近匹配的误差展示)\n');
    estUsed = false(numPeaks,1);
    for k = 1:K
        % 用 L2 距离在 (R,v) 空间做最近邻匹配
        diffs = (estRange - targetDistance(k)).^2 + (estVelocity - targetVelocity(k)).^2;
        diffs(estUsed) = inf;
        [~, idx] = min(diffs);
        estUsed(idx) = true;
        fprintf('真实 #%d: R=%.2f m, v=%.2f m/s  |  估计 #%d: R̂=%.2f, v̂=%.2f  |  ΔR=%.2f m, Δv=%.2f m/s\n', ...
            k, targetDistance(k), targetVelocity(k), idx, estRange(idx), estVelocity(idx), ...
            abs(estRange(idx)-targetDistance(k)), abs(estVelocity(idx)-targetVelocity(k)));
    end
end

figure('Name','Sensing Plots');
subplot(1,2,1);
imagesc(DopplerList, delayList*c0/2, 10*log10(abs(profile)+eps)); axis xy; colorbar;
xlabel('Doppler (Hz)'); ylabel('Range (m)'); title('Delay-Doppler Energy');
hold on; plot(estDoppl, estRange, 'rx', 'MarkerSize',10,'LineWidth',2); plot(targetDoppler, targetDistance, 'go', 'MarkerSize',8,'LineWidth',1.5); legend('est','true');

subplot(1,2,2);
plot(targetDistance, targetVelocity, 'go','MarkerSize',8,'LineWidth',1.5); hold on;
plot(estRange, estVelocity, 'rx','MarkerSize',10,'LineWidth',2); xlabel('Range (m)'); ylabel('Vel (m/s)'); title('Range-Velocity'); legend('true','est');

%% ============== 函数定义 ==============
function tfSignal = ISFFT(ddSignal, M, N)
    tfSignal = fft(ifft(ddSignal.').') * sqrt(N) / sqrt(M);
end

function tfSignal = WignerTransform(rxSignal, M, N)
    tfSignal = reshape(rxSignal, M, N);
    tfSignal = fft(tfSignal) / sqrt(M);
end

function ddSignal = SFFT(tfSignal, M, N)
    ddSignal = ifft(fft(tfSignal.').') / sqrt(N) * sqrt(M);
end

function ydd = OTFS_output(Xdd, T, delay, Doppler)
    [M, N] = size(Xdd);
    lt = ceil(delay / (T / M));
    deltaf = 1 / T;
    Xtf = ISFFT(Xdd, M, N);
    rt = exp(1j * 2 * pi * Doppler * (0:1:(M*N - 1))' * T / M) ...
       .* circshift(reshape( circshift(ifft(diag(exp(-1j * 2 * pi * (0:1:(M-1)) * deltaf * delay)) * Xtf ) * sqrt(M), - lt ), [], 1), lt);
    Rt = reshape(rt, M, N);
    Ydd = fft(Rt.').' / sqrt(N);
    ydd = Ydd(:);
end

function ydd = OTFS_approximatedOutput(Xdd, T, delay, Doppler)
    [M, N] = size(Xdd);
    lt = ceil(delay / (T / M));
    deltaf = 1 / T;
    kn = round(Doppler / (deltaf / N));
    Ydd = circshift(Xdd, [lt kn]);
    ydd = Ydd(:);
end

function [idxMN, vals] = nms2d(map, K, win)
    map = double(map);
    [M, N] = size(map);
    work = map;
    idxMN = zeros(K,2);
    vals  = zeros(K,1);
    wM = max(1, win(1)); wN = max(1, win(2));
    for k = 1:K
        [val, ind] = max(work(:));
        if ~isfinite(val)
            idxMN = idxMN(1:k-1,:); vals = vals(1:k-1);
            break;
        end
        vals(k) = val;
        [mi, ni] = ind2sub([M,N], ind);
        idxMN(k,:) = [mi, ni];
        r1 = max(1, mi - floor(wM/2));
        r2 = min(M, mi + floor(wM/2));
        c1 = max(1, ni - floor(wN/2));
        c2 = min(N, ni + floor(wN/2));
        work(r1:r2, c1:c2) = -inf;
    end
end
