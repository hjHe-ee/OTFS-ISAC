%% 多目标
clc; clear;  % 清空命令窗口和工作区

%% ================== 波形参数 ==================
M = 256;            % 子载波数量
N = 16;             % 符号数量
modSize = 4;        % 调制阶数(QPSK)
deltaf = 15e3 * 2^4;         % 子载波间隔(240kHz)
T = 1 / deltaf;               % 符号持续时间
cpSize = M / 4;               % 循环前缀长度
cpDuration = cpSize / M * T;  % 循环前缀持续时间

%% ================== 物理/信道参数 ==================
c0 = physconst('LightSpeed'); % 光速
fc = 30e9;                    % 载波频率(30GHz)
lambda_c = c0/fc;

% ---------- 多目标配置 ----------
K = 3;  % 目标数（可改）
targetDistance = [30, 45, 62];                 % m
targetVelocity = [72/3.6, -36/3.6, 18/3.6];    % m/s (正向/反向)
targetDelay    = range2time(targetDistance, c0);       % s  = 2R/c
targetDoppler  = speed2dop(2*targetVelocity, c0/fc);  % Hz ≈ 2v/λ

% 随机复系数（单位平均功率）
rng(2025);
targetCoefficient = exp(1j*2*pi*rand(K,1));

SNRdB = 10; % 信噪比(10dB)
maximumSensingRange = c0 * cpDuration / 2; % 最大感知距离（由CP决定）

%% ================== OTFS 发射机 ==================
dataBits = randi([0 1], M*N, log2(modSize));   % 随机比特
dataDe   = bi2de(dataBits);
dataDe   = reshape(dataDe, M, N);
data     = qammod(dataDe, modSize, 'UnitAveragePower', true); % QPSK/QAM
ddSignal = data;                                % 时延-多普勒域信号

tfSignal = ISFFT(ddSignal, M, N);               % DD -> TF
txFrame  = ifft(tfSignal) * sqrt(M);            % 每符号 IFFT
txSignal = reshape(txFrame, [], 1);             % 串行化

%% ================== 多目标信道实现 ==================
% 说明：以下实现与单目标一致的物理建模思路：先到TF，再施加delay/Doppler相位，再回到t域/串行
%      但为减少重复FFT，我们直接在 t 域上对 txSignal 施加与单目标相同的构造，再对各目标求和。

tfSignal_base = fft(reshape(txSignal, M, N)) / sqrt(M);  % 以便重用（TF）

rxSignal = zeros(M*N, 1);
for k = 1:K
    alpha  = targetCoefficient(k);
    delay  = targetDelay(k);
    doppler = targetDoppler(k);

    % 到TF域施加延迟（子载波相位斜坡），回到t域并施加采样延迟（循环移位）
    phaseDelay = exp(-1j*2*pi*(0:(M-1)).' * deltaf * delay);  % M×1
    Xtf_delayed = (diag(phaseDelay) * tfSignal_base);         % M×N

    lt = ceil(delay / (T/M));  % t域对应的采样点
    temp_t = ifft(Xtf_delayed)*sqrt(M);        % M×N
    temp_t = circshift(temp_t, -lt, 1);        % 时延
    temp_t_vec = reshape(temp_t, [], 1);       % M*N×1
    temp_t_vec = circshift(temp_t_vec, lt);    % 环移一致性

    % 施加连续多普勒相位
    dopplerEffect = exp(1j*2*pi*doppler * (0:(M*N-1)).' * T/M);  % M*N×1

    rxSignal = rxSignal + alpha .* dopplerEffect .* temp_t_vec;
end

% 加噪声
rxSignal = awgn(rxSignal, SNRdB, 'measured');

%% ================== 感知接收机 ==================
Ytf = WignerTransform(rxSignal, M, N);  % 时域 -> TF
Ydd = SFFT(Ytf, M, N);                  % TF -> DD
ydd = Ydd(:);                           % 列向量

%% ================== 两阶段感知估计（多目标） ==================
% --------- 粗搜网格 ---------
delayList   = (0:(M-1)) * T / M;             % s
DopplerList = (-N/2:(N/2-1)) * deltaf / N;   % Hz

% --------- 相关能量谱 P(τ,ν) ----------
profile = zeros(M, N);
for m = 1:length(delayList)
    for n = 1:length(DopplerList)
        ydd_p = OTFS_approximatedOutput(ddSignal, T, delayList(m), DopplerList(n));
        profile(m, n) = abs(ydd_p' * ydd)^2;
    end
end

% --------- 峰值检测（NMS） ----------
numPeaks = K;             % 期望检测的目标数（可适当> K）
suppWindow = [5, 3];      % 抑制窗口 [delayWin, dopWin]（按网格点）
[peak_mn, peak_vals] = nms2d(profile, numPeaks, suppWindow);

% --------- 对每个峰做黄金分割精搜 ----------
phi = (sqrt(5)-1)/2;
estDelay = zeros(numPeaks,1);
estDoppl = zeros(numPeaks,1);
estAlpha = zeros(numPeaks,1);

for p = 1:numPeaks
    mi = peak_mn(p,1);
    ni = peak_mn(p,2);

    % 将延迟区间、Doppler区间设置在峰周围的两个网格点之间
    a1 = max(mi-2, 1); b1 = min(mi, M);
    a2 = (ni - N/2 - 2); b2 = (ni - N/2);
    % 黄金分割迭代次数
    Kiter = 60;

    a1r = a1; b1r = b1; a2r = a2; b2r = b2;
    for k = 1:Kiter
        I1 = b1r - a1r;  I2 = b2r - a2r;
        x1 = a1r + (1 - phi)*I1;  x2 = a1r + phi*I1;
        y1 = a2r + (1 - phi)*I2;  y2 = a2r + phi*I2;

        ydd_11 = OTFS_output(ddSignal, T, x1*T/M, y1*deltaf/N);
        ydd_12 = OTFS_output(ddSignal, T, x1*T/M, y2*deltaf/N);
        ydd_21 = OTFS_output(ddSignal, T, x2*T/M, y1*deltaf/N);
        ydd_22 = OTFS_output(ddSignal, T, x2*T/M, y2*deltaf/N);

        f11 = abs(ydd_11' * ydd)^2;
        f12 = abs(ydd_12' * ydd)^2;
        f21 = abs(ydd_21' * ydd)^2;
        f22 = abs(ydd_22' * ydd)^2;

        [~, fmax] = max([f11, f12, f21, f22]);
        switch fmax
            case 1, b1r = x2; b2r = y2;
            case 2, b1r = x2; a2r = y1;
            case 3, a1r = x1; b2r = y2;
            case 4, a1r = x1; a2r = y1;
        end
    end

    estDelay(p) = (a1r + b1r)/2 * T/M;
    estDoppl(p) = (a2r + b2r)/2 * deltaf/N;

    % 估计对应路径的复系数（最小二乘）
    Hp = OTFS_output(ddSignal, T, estDelay(p), estDoppl(p));
    estAlpha(p) = (Hp' * Hp) \ (Hp' * ydd);
end

% 估计距离/速度
estRange    = estDelay * c0 / 2;
estVelocity = estDoppl * lambda_c / 2;

%% ================== 显示结果 ==================
disp('===== 多目标感知估计结果 =====');
for p = 1:numPeaks
    fprintf('目标%2d:  R=%.2f m, v=%.2f m/s, |α|=%.2f\n', ...
        p, estRange(p), estVelocity(p), abs(estAlpha(p)));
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

% ============== 可视化（能量谱 + 估计/真实散点） ==============
figure;
subplot(1,2,1);
imagesc(DopplerList, delayList*c0/2, 10*log10(abs(profile).^2 + eps));
axis xy; colorbar;
xlabel('多普勒频率 (Hz)'); ylabel('距离 (m)'); title('时延-多普勒相关能量谱 P(\tau,\nu)');
hold on;
plot(estDoppl, estRange, 'rx', 'MarkerSize',10,'LineWidth',2);
if ~isempty(targetDoppler)
    hold on; plot(targetDoppler, targetDistance, 'go', 'MarkerSize',8,'LineWidth',1.5);
    legend('估计','真实');
end

subplot(1,2,2);
plot(targetDistance, targetVelocity, 'go', 'MarkerSize',8,'LineWidth',1.5); hold on;
plot(estRange,    estVelocity,    'rx', 'MarkerSize',10,'LineWidth',2);
grid on; xlabel('距离 (m)'); ylabel('速度 (m/s)'); title('距离-速度二维散点（真实 vs 估计）');
legend('真实','估计');

%% ================== 函数定义 ==================
function tfSignal = ISFFT(ddSignal, M, N)
% 逆辛傅里叶: 时延-多普勒 -> 时频
tfSignal = fft(ifft(ddSignal.').') * sqrt(N) / sqrt(M);
end

function tfSignal = WignerTransform(rxSignal, M, N)
% Wigner变换(这里等价为按符号块整形 + 子载波FFT)
tfSignal = reshape(rxSignal, M, N);
tfSignal = fft(tfSignal) / sqrt(M);
end

function ddSignal = SFFT(tfSignal, M, N)
% 辛傅里叶: 时频 -> 时延-多普勒
ddSignal = ifft(fft(tfSignal.').') / sqrt(N) * sqrt(M);
end

function ydd = OTFS_output(Xdd, T, delay, Doppler)
% OTFS精确输出模型（与原代码一致）
[M, N] = size(Xdd);
lt = ceil(delay / (T / M));
deltaf = 1 / T;
Xtf = ISFFT(Xdd, M, N);
rt = exp(1j * 2 * pi * Doppler * (0:1:(M*N - 1))' * T / M) ...
   .* circshift(reshape( ...
        circshift(ifft(diag(exp(-1j * 2 * pi * (0:1:(M-1)) *  deltaf * delay)) * Xtf ) * sqrt(M), - lt ), ...
        [], 1), lt);
Rt = reshape(rt, M, N);
Ydd = fft(Rt.').' / sqrt(N);
ydd = Ydd(:);
end

function ydd = OTFS_approximatedOutput(Xdd, T, delay, Doppler)
% OTFS近似输出模型（粗搜索用）
[M, N] = size(Xdd);
lt = ceil(delay / (T / M));
deltaf = 1 / T;
kn = ceil(Doppler / (deltaf / N));
Ydd = circshift(Xdd, [lt kn]);
ydd = Ydd(:);
end

function [idxMN, vals] = nms2d(map, K, win)
% 简单二维非极大值抑制，选出K个峰（分散）
% map: MxN 矩阵；win=[wM,wN] 抑制窗口（奇偶均可）
    map = double(map);
    [M, N] = size(map);
    work = map;
    idxMN = zeros(K,2);
    vals  = zeros(K,1);

    wM = max(1, win(1));
    wN = max(1, win(2));

    for k = 1:K
        [val, ind] = max(work(:));
        if ~isfinite(val)
            idxMN = idxMN(1:k-1,:); vals = vals(1:k-1);
            break;
        end
        vals(k) = val;
        [mi, ni] = ind2sub([M,N], ind);
        idxMN(k,:) = [mi, ni];

        % 抑制邻域
        r1 = max(1, mi - floor(wM/2));
        r2 = min(M, mi + floor(wM/2));
        c1 = max(1, ni - floor(wN/2));
        c2 = min(N, ni + floor(wN/2));
        work(r1:r2, c1:c2) = -inf;
    end
end
