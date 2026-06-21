const wsStatusDot = document.getElementById('ws-status-dot');
const wsStatusText = document.getElementById('ws-status-text');
const folderInput = document.getElementById('folder-input');
const uploadButton = document.getElementById('btn-upload');
const retryErrorsButton = document.getElementById('btn-retry-errors');
const clearErrorsButton = document.getElementById('btn-clear-errors');
const stopAllTasksButton = document.getElementById('btn-stop-all-tasks');
const folderSummary = document.getElementById('folder-summary');
const selectedCount = document.getElementById('selected-count');
const queuedCount = document.getElementById('queued-count');
const errorCount = document.getElementById('error-count');
const completedCount = document.getElementById('completed-count');
const batchIdLabel = document.getElementById('batch-id');
const globalStatusMsg = document.getElementById('global-status-msg');
const taskGrid = document.getElementById('task-grid');
const emptyState = document.getElementById('empty-state');
const viewTabs = Array.from(document.querySelectorAll('.view-tab'));
const viewPanels = Array.from(document.querySelectorAll('.view-panel'));
const historyGrid = document.getElementById('history-grid');
const historyEmpty = document.getElementById('history-empty');
const historySummary = document.getElementById('history-summary');
const refreshHistoryButton = document.getElementById('btn-refresh-history');

const boardIp = document.getElementById('board-ip');
const boardState = document.getElementById('board-state');
const boardLastSeen = document.getElementById('board-last-seen');
const restartBoardButton = document.getElementById('btn-restart-board');
const updateBoardButton = document.getElementById('btn-update-board');
const stopBoardButton = document.getElementById('btn-stop-board');
const boardControlStatus = document.getElementById('board-control-status');
const refreshLogButton = document.getElementById('btn-refresh-log');
const boardLog = document.getElementById('board-log');
const cpuValue = document.getElementById('cpu-value');
const memoryValue = document.getElementById('memory-value');
const tempValue = document.getElementById('temp-value');
const npuFreqValue = document.getElementById('npu-freq-value');
const npuCoreElements = [0, 1, 2].map((core) => ({
    value: document.getElementById(`npu-core-${core}-value`),
}));
const systemChartCanvas = document.getElementById('system-chart');
const npuChartCanvas = document.getElementById('npu-chart');
const temperatureChartCanvas = document.getElementById('temperature-chart');
const frequencyChartCanvas = document.getElementById('frequency-chart');

const focusTask = document.getElementById('focus-task');
const focusStatus = document.getElementById('focus-status');
const focusEncode = document.getElementById('focus-encode');
const focusDecode = document.getElementById('focus-decode');
const focusSize = document.getElementById('focus-size');

const imageExtensions = new Set(['jpg', 'jpeg', 'png', 'bmp', 'webp', 'tif', 'tiff']);
const selectedFiles = new Map();
const tasksById = new Map();
let selectedFileList = [];
let latestBoardSeenAt = null;
let ws = null;
let logRefreshInFlight = false;
let historyRefreshInFlight = false;
let selectedFolderName = '';

class LineChart {
    constructor(canvas, series, options = {}) {
        this.canvas = canvas;
        this.series = series;
        this.min = Number(options.min ?? 0);
        this.max = Number(options.max ?? 100);
        this.limit = Number(options.limit ?? 150);
        this.values = new Map(series.map((item) => [item.key, []]));
        this.resizeObserver = new ResizeObserver(() => this.draw());
        this.resizeObserver.observe(canvas);
    }

    add(sample) {
        for (const item of this.series) {
            const history = this.values.get(item.key);
            const value = Number(sample[item.key]);
            history.push(Number.isFinite(value) ? value : null);
            if (history.length > this.limit) history.shift();
        }
        this.draw();
    }

    draw() {
        const rect = this.canvas.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const ratio = Math.max(1, window.devicePixelRatio || 1);
        const width = Math.round(rect.width * ratio);
        const height = Math.round(rect.height * ratio);
        if (this.canvas.width !== width || this.canvas.height !== height) {
            this.canvas.width = width;
            this.canvas.height = height;
        }

        const ctx = this.canvas.getContext('2d');
        ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
        ctx.clearRect(0, 0, rect.width, rect.height);

        const left = 4;
        const right = rect.width - 4;
        const top = 5;
        const bottom = rect.height - 5;
        ctx.lineWidth = 1;
        ctx.strokeStyle = '#d8dee6';
        for (let index = 0; index <= 4; index += 1) {
            const y = top + ((bottom - top) * index) / 4;
            ctx.beginPath();
            ctx.moveTo(left, y);
            ctx.lineTo(right, y);
            ctx.stroke();
        }

        const span = Math.max(1, this.max - this.min);
        for (const item of this.series) {
            const history = this.values.get(item.key);
            if (!history.length) continue;
            ctx.beginPath();
            ctx.lineWidth = 2;
            ctx.strokeStyle = item.color;
            let drawing = false;
            history.forEach((value, index) => {
                if (value === null) {
                    drawing = false;
                    return;
                }
                const x = history.length === 1
                    ? right
                    : left + ((right - left) * index) / (history.length - 1);
                const normalized = Math.max(0, Math.min(1, (value - this.min) / span));
                const y = bottom - normalized * (bottom - top);
                if (!drawing) {
                    ctx.moveTo(x, y);
                    drawing = true;
                } else {
                    ctx.lineTo(x, y);
                }
            });
            ctx.stroke();
        }
    }
}

const systemChart = new LineChart(systemChartCanvas, [
    {key: 'cpu', color: '#146c70'},
    {key: 'memory', color: '#b56a00'},
]);
const npuChart = new LineChart(npuChartCanvas, [
    {key: 'core0', color: '#218553'},
    {key: 'core1', color: '#c43d4b'},
    {key: 'core2', color: '#3e70b2'},
]);
const temperatureChart = new LineChart(
    temperatureChartCanvas,
    [{key: 'temperature', color: '#c43d4b'}],
    {min: 20, max: 100},
);
const frequencyChart = new LineChart(
    frequencyChartCanvas,
    [{key: 'frequency', color: '#3e70b2'}],
    {min: 0, max: 1200},
);

function escapeHtml(value) {
    return String(value ?? '')
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#039;');
}

function isImage(file) {
    const ext = file.name.split('.').pop().toLowerCase();
    return imageExtensions.has(ext);
}

function relativePathFor(file) {
    return file.webkitRelativePath || file.name;
}

function statusText(status) {
    const names = {
        queued: 'queued',
        assigned: 'assigned',
        compressing: 'compressing',
        transmitting_cnz: 'transmitting',
        cnz_ready: 'hms ready',
        decoding: 'decoding',
        cancel_requested: 'stopping decode',
        decode_stopped: 'decode stopped',
        stopped: 'stopped',
        completed: 'completed',
        stored: 'stored',
        deleted: 'deleted',
        error: 'error',
    };
    return names[status] || status || 'pending';
}

function formatSeconds(value) {
    if (value === undefined || value === null || value === '') return '-';
    const numeric = Number(value);
    return Number.isFinite(numeric) ? `${numeric.toFixed(numeric < 10 ? 2 : 1)}s` : `${value}s`;
}

function formatKb(value) {
    if (value === undefined || value === null || value === '') return '-';
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return `${value} KB`;
    if (numeric >= 1024) return `${(numeric / 1024).toFixed(2)} MB`;
    return `${numeric.toFixed(1)} KB`;
}

function formatQualityValue(value, digits = 2) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return '-';
    return numeric.toFixed(digits);
}

function qualityMetric(label, value, title) {
    return `
        <div class="quality-metric" title="${escapeHtml(title)}">
            <span>${escapeHtml(label)}</span>
            <strong>${escapeHtml(value)}</strong>
        </div>
    `;
}

function renderQualityMetrics(container, metrics) {
    if (!container) return;
    if (!metrics || !metrics.available) {
        container.innerHTML = `<span class="quality-state">${escapeHtml(metrics?.reason || 'Comparison unavailable')}</span>`;
        container.classList.add('unavailable');
        return;
    }

    const ssim = formatQualityValue(metrics.ssim, 4);
    const colorDeltaPercent = `${formatQualityValue(metrics.color_delta_percent, 2)}%`;
    const mse = formatQualityValue(metrics.mse, 2);
    const psnr = Number(metrics.psnr) >= 99 ? '99+ dB' : `${formatQualityValue(metrics.psnr, 1)} dB`;
    const bpp = metrics.bpp === undefined || metrics.bpp === null ? '-' : formatQualityValue(metrics.bpp, 4);
    const metricSize = Array.isArray(metrics.metric_size) ? metrics.metric_size.join(' x ') : '-';
    const resizeNote = metrics.restored_resized ? 'restored resized for comparison' : 'same output size';
    container.classList.remove('unavailable');
    container.innerHTML = `
        <div class="quality-grid">
            ${qualityMetric('SSIM', ssim, 'Structural similarity, higher is better')}
            ${qualityMetric('Color Diff %', colorDeltaPercent, 'Mean RGB color distance as a percent of the maximum possible RGB distance, lower is better')}
            ${qualityMetric('MSE', mse, 'Mean squared pixel loss, lower is better')}
            ${qualityMetric('PSNR', psnr, 'Peak signal-to-noise ratio, higher is better')}
            ${qualityMetric('BPP', bpp, 'Compressed payload bits per source pixel, lower is better at comparable quality')}
        </div>
        <div class="quality-note">Original resolution ${metricSize} / ${resizeNote}</div>
    `;
}

async function loadHistoryQuality(card, item) {
    const container = card.querySelector('[data-quality]');
    if (!container) return;
    if (!item.quality_url) {
        renderQualityMetrics(container, {available: false, reason: 'Source unavailable for comparison'});
        return;
    }
    const calculateButton = container.querySelector('.quality-calculate');
    if (calculateButton) {
        calculateButton.disabled = true;
        calculateButton.textContent = 'Calculating';
    }
    container.classList.remove('unavailable');
    container.innerHTML = '<span class="quality-state">Calculating original metrics</span>';
    try {
        const url = new URL(item.quality_url, window.location.origin);
        const response = await fetch(`${url.pathname}${url.search}`);
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Comparison failed');
        }
        renderQualityMetrics(container, data);
    } catch (error) {
        console.error(error);
        renderQualityMetrics(container, {available: false, reason: error.message || 'Comparison failed'});
    }
}

function updateCounts() {
    const tasks = Array.from(tasksById.values()).map((item) => item.task || {});
    const activeStatuses = new Set([
        'queued',
        'assigned',
        'compressing',
        'transmitting_cnz',
        'cnz_ready',
        'decoding',
        'cancel_requested',
    ]);
    queuedCount.textContent = tasks.filter((task) => activeStatuses.has(task.status)).length;
    errorCount.textContent = tasks.filter((task) => task.status === 'error').length;
    completedCount.textContent = tasks.filter((task) => task.status === 'completed').length;
    const visibleTasks = tasks.filter((task) => !['completed', 'deleted'].includes(task.status));
    emptyState.classList.toggle('hidden', visibleTasks.length > 0);
}

function removeTasks(taskIds) {
    for (const taskId of taskIds || []) {
        const item = tasksById.get(taskId);
        if (item && item.card) {
            item.card.remove();
        }
        tasksById.delete(taskId);
    }
    updateCounts();
}

async function clearTasksByStatus(status) {
    const response = await fetch(`/api/tasks?status=${encodeURIComponent(status)}`, {method: 'DELETE'});
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.detail || `Failed to clear ${status} tasks`);
    }
    removeTasks(data.task_ids || []);
    globalStatusMsg.textContent = `Cleared ${data.deleted || 0} ${status} task(s)`;
}

async function retryErrorTasks() {
    const response = await fetch('/api/tasks/retry-errors', {method: 'POST'});
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.detail || 'Failed to retry error tasks');
    }
    (data.tasks || []).forEach(updateTask);
    globalStatusMsg.textContent = `Retried ${data.retried || 0} error task(s)`;
}

async function stopAllTasks() {
    if (!stopAllTasksButton) return;
    stopAllTasksButton.disabled = true;
    globalStatusMsg.textContent = 'Stopping all active tasks';
    try {
        const response = await fetch('/api/tasks/stop-all', {method: 'POST'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to stop all tasks');
        }
        (data.tasks || []).forEach(updateTask);
        const stopped = Number(data.stopped || 0);
        const boardMessage = data.board_result?.status === 'error'
            ? `; board stop failed: ${data.board_result.message || 'unknown error'}`
            : '';
        globalStatusMsg.textContent = stopped
            ? `Stopped ${stopped} active task(s)${boardMessage}`
            : 'No active tasks to stop';
    } catch (error) {
        console.error(error);
        globalStatusMsg.textContent = error.message || 'Failed to stop all tasks';
    } finally {
        stopAllTasksButton.disabled = false;
    }
}

async function stopDecodeTask(taskId) {
    const item = tasksById.get(taskId);
    const button = item?.card?.querySelector('.task-stop-decode');
    if (button) button.disabled = true;
    try {
        const response = await fetch(`/api/tasks/${encodeURIComponent(taskId)}/stop-decode`, {method: 'POST'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to stop decode');
        }
        if (data.task) updateTask(data.task);
        globalStatusMsg.textContent = `Stopping decode: ${item?.task?.original_name || taskId}`;
    } catch (error) {
        console.error(error);
        globalStatusMsg.textContent = error.message || 'Failed to stop decode';
        if (button) button.disabled = false;
    }
}

async function deleteTask(taskId) {
    const item = tasksById.get(taskId);
    const button = item?.card?.querySelector('.task-delete');
    if (button) button.disabled = true;
    try {
        const response = await fetch(`/api/tasks/${encodeURIComponent(taskId)}`, {method: 'DELETE'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to delete task');
        }
        removeTasks([taskId]);
        await loadHistory();
        globalStatusMsg.textContent = `Deleted ${data.deleted_files || 0} file(s)`;
    } catch (error) {
        console.error(error);
        globalStatusMsg.textContent = error.message || 'Failed to delete task';
        if (button) button.disabled = false;
    }
}

function makeCard(task, fileEntry) {
    const card = document.createElement('article');
    card.className = 'image-card';
    card.dataset.taskId = task.task_id;
    const originalSource = fileEntry ? fileEntry.url : task.source_url;
    card.innerHTML = `
        <div class="card-head">
            <span class="status-pill">queued</span>
            <span class="file-name" title="${escapeHtml(task.relative_path || task.original_name || task.task_id)}">
                ${escapeHtml(task.original_name || task.relative_path || task.task_id)}
            </span>
            <div class="card-actions">
                <button class="button secondary small task-stop-decode" type="button">Stop Decode</button>
                <button class="button danger small task-delete" type="button">Delete</button>
            </div>
        </div>
        <div class="thumb-row">
            <figure>
                <div class="thumb-box original-box">
                    ${originalSource ? `<img class="original-img" src="${escapeHtml(originalSource)}" alt="Original">` : '<span class="placeholder">Original</span>'}
                </div>
                <figcaption>Original</figcaption>
            </figure>
            <figure>
                <div class="thumb-box result-box">
                    <span class="placeholder">Waiting</span>
                    <img class="result-img" alt="Restored">
                </div>
                <figcaption>Restored</figcaption>
            </figure>
        </div>
        <div class="card-metrics">
            <span>Enc <strong class="metric-encode">-</strong></span>
            <span>Dec <strong class="metric-decode">-</strong></span>
            <span>Payload <strong class="metric-size">-</strong></span>
        </div>
    `;
    card.querySelector('.task-stop-decode').addEventListener('click', () => stopDecodeTask(task.task_id));
    card.querySelector('.task-delete').addEventListener('click', () => deleteTask(task.task_id));
    taskGrid.prepend(card);
    return card;
}

function ensureTask(task) {
    const taskId = task.task_id;
    if (!taskId) return null;

    const existing = tasksById.get(taskId);
    if (existing) {
        existing.task = {...existing.task, ...task, metrics: {...(existing.task.metrics || {}), ...(task.metrics || {})}};
        if (!existing.card && existing.task.status !== 'completed') {
            existing.card = makeCard(existing.task, existing.fileEntry);
        }
        return existing;
    }

    const fileEntry = selectedFiles.get(task.relative_path) || null;
    const card = task.status === 'completed' ? null : makeCard(task, fileEntry);
    const item = {task: task, fileEntry: fileEntry, card: card};
    tasksById.set(taskId, item);
    return item;
}

function updateTask(task) {
    const item = ensureTask(task);
    if (!item) return;

    const merged = item.task;
    const card = item.card;
    const status = merged.status || 'queued';
    const metrics = merged.metrics || {};
    if (status === 'completed') {
        if (card) card.remove();
        item.card = null;
        loadHistory();
    } else if (card) {
        card.className = `image-card status-${status}`;
        card.querySelector('.status-pill').textContent = statusText(status);
        card.querySelector('.metric-encode').textContent = formatSeconds(metrics.encode_time);
        card.querySelector('.metric-decode').textContent = formatSeconds(metrics.decode_time);
        card.querySelector('.metric-size').textContent = formatKb(metrics.payload_size_kb || metrics.size_kb);

        const stopButton = card.querySelector('.task-stop-decode');
        const canStopDecode = ['cnz_ready', 'decoding', 'cancel_requested'].includes(status);
        stopButton.hidden = !canStopDecode;
        stopButton.disabled = status === 'cancel_requested';

        const resultImg = card.querySelector('.result-img');
        const resultPlaceholder = card.querySelector('.result-box .placeholder');
        const urls = merged.result_urls || (merged.result_url ? [merged.result_url] : []);
        if (urls.length > 0) {
            resultImg.src = `${urls[0]}?t=${Date.now()}`;
            resultImg.style.display = 'block';
            resultPlaceholder.style.display = 'none';
        }
    }

    focusTask.textContent = merged.original_name || merged.relative_path || merged.task_id;
    focusStatus.textContent = statusText(status);
    focusEncode.textContent = formatSeconds(metrics.encode_time);
    focusDecode.textContent = formatSeconds(metrics.decode_time);
    focusSize.textContent = formatKb(metrics.payload_size_kb || metrics.size_kb);

    globalStatusMsg.textContent = `${statusText(status)}: ${merged.original_name || merged.task_id}`;
    updateCounts();
}

function setActiveView(viewName) {
    viewTabs.forEach((tab) => {
        const active = tab.dataset.view === viewName;
        tab.classList.toggle('active', active);
        tab.setAttribute('aria-selected', active ? 'true' : 'false');
    });
    viewPanels.forEach((panel) => {
        const active = panel.id === `view-${viewName}`;
        panel.classList.toggle('active', active);
        panel.hidden = !active;
    });
    if (viewName === 'history') loadHistory();
    if (viewName === 'logs') refreshBoardLog();
}

function formatDateTime(timestamp) {
    const numeric = Number(timestamp);
    if (!Number.isFinite(numeric) || numeric <= 0) return '-';
    return new Date(numeric * 1000).toLocaleString();
}

function makeHistoryCard(item) {
    const card = document.createElement('article');
    card.className = 'history-card';
    const sourceMarkup = item.source_url
        ? `<img src="${escapeHtml(item.source_url)}" alt="Original">`
        : '<span class="placeholder">Source unavailable</span>';
    const qualityPrompt = item.quality_url
        ? `<div class="quality-empty">
                <span class="quality-state">Metrics not calculated</span>
                <button class="button secondary small quality-calculate" type="button">Calculate Metrics</button>
           </div>`
        : '<span class="quality-state">Source unavailable for comparison</span>';
    card.innerHTML = `
        <div class="card-head">
            <span class="status-pill">restored</span>
            <span class="file-name" title="${escapeHtml(item.relative_path || item.original_name || item.filename)}">
                ${escapeHtml(item.original_name || item.filename)}
            </span>
            <button class="button danger small history-delete" type="button">Delete</button>
        </div>
        <div class="thumb-row">
            <figure>
                <div class="thumb-box">${sourceMarkup}</div>
                <figcaption>Original</figcaption>
            </figure>
            <figure>
                <div class="thumb-box">
                    <img src="${escapeHtml(item.result_url)}?t=${Number(item.modified_at || Date.now())}" alt="Restored">
                </div>
                <figcaption>Restored</figcaption>
            </figure>
        </div>
        <div class="history-meta">
            <span>${formatKb(item.size_kb)}</span>
            <span>${item.legacy ? 'Legacy output' : 'Restored file'}</span>
        </div>
        <div class="history-quality" data-quality>
            ${qualityPrompt}
        </div>
    `;
    card.querySelector('.history-delete').addEventListener('click', async (event) => {
        const button = event.currentTarget;
        button.disabled = true;
        try {
            const response = await fetch(`/api/history/${encodeURIComponent(item.history_id)}`, {method: 'DELETE'});
            const data = await response.json();
            if (!response.ok) {
                throw new Error(data.detail || 'Failed to delete history image');
            }
            card.remove();
            await loadHistory();
        } catch (error) {
            console.error(error);
            historySummary.textContent = error.message || 'Failed to delete history image';
            button.disabled = false;
        }
    });
    const qualityButton = card.querySelector('.quality-calculate');
    if (qualityButton) {
        qualityButton.addEventListener('click', () => loadHistoryQuality(card, item));
    }
    return card;
}

async function deleteHistoryBatch(batch, container) {
    const batchName = batch.batch_name || 'this file package';
    if (!window.confirm(`Delete "${batchName}" and all of its restored files?`)) return;

    const button = container.querySelector('.history-batch-delete');
    if (button) button.disabled = true;
    try {
        const response = await fetch(`/api/history/batch/${encodeURIComponent(batch.batch_key)}`, {method: 'DELETE'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to delete history package');
        }
        container.remove();
        await loadHistory();
        historySummary.textContent = `Deleted package "${batchName}" (${data.deleted_files || 0} file(s))`;
    } catch (error) {
        console.error(error);
        historySummary.textContent = error.message || 'Failed to delete history package';
        if (button) button.disabled = false;
    }
}

function makeHistoryBatch(batch) {
    const details = document.createElement('details');
    details.className = 'history-batch';
    details.open = true;

    const items = batch.items || [];
    const summary = document.createElement('summary');
    summary.className = 'history-batch-head';
    summary.innerHTML = `
        <div class="history-batch-title">
            <strong title="${escapeHtml(batch.batch_name || batch.batch_key)}">
                ${escapeHtml(batch.batch_name || batch.batch_key)}
            </strong>
            <span>${items.length} image(s) - ${formatDateTime(batch.modified_at)}</span>
        </div>
        <button class="button danger small history-batch-delete" type="button">Delete Package</button>
    `;

    const grid = document.createElement('div');
    grid.className = 'history-batch-items';
    grid.replaceChildren(...items.map(makeHistoryCard));

    summary.querySelector('.history-batch-delete').addEventListener('click', (event) => {
        event.preventDefault();
        event.stopPropagation();
        deleteHistoryBatch(batch, details);
    });

    details.append(summary, grid);
    return details;
}

async function loadHistory() {
    if (!historyGrid || historyRefreshInFlight) return;
    historyRefreshInFlight = true;
    if (refreshHistoryButton) refreshHistoryButton.disabled = true;
    try {
        const response = await fetch('/api/history');
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to load history');
        }
        const items = data.items || [];
        let batches = (data.batches || []).filter((batch) => (batch.items || []).length > 0);
        if (!batches.length && items.length) {
            batches = [{
                batch_key: 'legacy_outputs',
                batch_name: 'Legacy outputs',
                modified_at: Math.max(...items.map((item) => Number(item.modified_at || 0))),
                items,
            }];
        }
        historyGrid.replaceChildren(...batches.map(makeHistoryBatch));
        historyEmpty.classList.toggle('hidden', items.length > 0);
        historySummary.textContent = `${batches.length} file package(s), ${items.length} restored image(s) on local disk`;
    } catch (error) {
        console.error(error);
        historySummary.textContent = error.message || 'Failed to load history';
    } finally {
        historyRefreshInFlight = false;
        if (refreshHistoryButton) refreshHistoryButton.disabled = false;
    }
}

function connectWebSocket() {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(`${protocol}//${window.location.host}/ws`);

    ws.onopen = () => {
        wsStatusDot.classList.add('connected');
        wsStatusText.textContent = 'Connected';
    };

    ws.onclose = () => {
        wsStatusDot.classList.remove('connected');
        wsStatusText.textContent = 'Reconnecting';
        setTimeout(connectWebSocket, 2000);
    };

    ws.onmessage = (event) => {
        try {
            handleServerEvent(JSON.parse(event.data));
        } catch (error) {
            console.error('Bad websocket payload', error);
        }
    };
}

function handleServerEvent(message) {
    const {event, data} = message;
    if (!event) return;

    if (event === 'snapshot') {
        (data.tasks || []).forEach(updateTask);
        const latestTask = (data.tasks || [])
            .filter((task) => task.batch_name)
            .sort((a, b) => Number(b.created_at || b.updated_at || 0) - Number(a.created_at || a.updated_at || 0))[0];
        if (latestTask) batchIdLabel.textContent = latestTask.batch_name;
        if (data.board_metrics) updateBoardMetrics(data.board_metrics);
        return;
    }

    if (event === 'batch_created') {
        batchIdLabel.textContent = data.batch_name || data.batch_id || '-';
        (data.tasks || []).forEach(updateTask);
        updateCounts();
        return;
    }

    if (event === 'board_metrics') {
        updateBoardMetrics(data || {});
        return;
    }

    if (event === 'board_control') {
        updateBoardControlStatus(data || {});
        return;
    }

    if (event === 'tasks_deleted') {
        removeTasks((data || {}).task_ids || []);
        return;
    }

    if (event === 'history_updated') {
        loadHistory();
        return;
    }

    if (['status_update', 'cnz_uploaded', 'task_completed'].includes(event)) {
        updateTask(data || {});
    }
}

function setMetric(valueElement, rawValue, suffix = '%') {
    const value = Number(rawValue);
    if (!Number.isFinite(value)) {
        valueElement.textContent = '-';
        return;
    }
    valueElement.textContent = `${value.toFixed(1)}${suffix}`;
}

function updateBoardMetrics(data) {
    latestBoardSeenAt = Number(data.received_at || data.timestamp || Date.now() / 1000) * 1000;
    boardState.textContent = 'online';
    boardState.classList.add('online');
    boardIp.textContent = data.board_ip || '192.168.137.3';
    setMetric(cpuValue, data.cpu_percent);
    setMetric(memoryValue, data.memory_percent);
    const npuValues = updateNpuCores(data.npu_core_loads || []);

    const temp = Number(data.cpu_temp_c);
    tempValue.textContent = Number.isFinite(temp) ? `${temp.toFixed(1)}C` : '-';

    const freq = Number(data.npu_freq_mhz);
    npuFreqValue.textContent = Number.isFinite(freq) ? `${freq.toFixed(0)} MHz` : '-';

    systemChart.add({cpu: data.cpu_percent, memory: data.memory_percent});
    npuChart.add(npuValues);
    temperatureChart.add({temperature: temp});
    frequencyChart.add({frequency: freq});
    updateBoardAge();
}

function updateNpuCores(coreLoads) {
    const byCore = new Map();
    for (const item of coreLoads || []) {
        byCore.set(Number(item.core), Number(item.percent));
    }
    npuCoreElements.forEach((elements, core) => {
        setMetric(elements.value, byCore.get(core));
    });
    return {
        core0: byCore.get(0),
        core1: byCore.get(1),
        core2: byCore.get(2),
    };
}

function updateBoardControlStatus(data) {
    if (!boardControlStatus) return;
    if (data.status === 'restarted') {
        const pid = data.pid ? ` pid ${data.pid}` : '';
        boardControlStatus.textContent = `restarted${pid}`;
        boardControlStatus.classList.remove('error');
        return;
    }
    if (data.status === 'updated') {
        boardControlStatus.textContent = 'updated; restart to apply';
        boardControlStatus.classList.remove('error');
        return;
    }
    if (data.status === 'error') {
        boardControlStatus.textContent = data.message || 'restart failed';
        boardControlStatus.classList.add('error');
        return;
    }
    boardControlStatus.textContent = String(data.status || '-');
}

function setBoardControlsDisabled(disabled) {
    [restartBoardButton, updateBoardButton, stopBoardButton].forEach((button) => {
        if (button) button.disabled = disabled;
    });
}

async function restartBoardWorker() {
    if (!restartBoardButton) return;
    setBoardControlsDisabled(true);
    boardControlStatus.textContent = 'restarting';
    boardControlStatus.classList.remove('error');
    try {
        const response = await fetch('/board/restart-worker', {method: 'POST'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Board restart failed');
        }
        updateBoardControlStatus(data);
    } catch (error) {
        console.error(error);
        updateBoardControlStatus({status: 'error', message: error.message || 'restart failed'});
    } finally {
        setBoardControlsDisabled(false);
    }
}

async function updateBoardWorker() {
    if (!updateBoardButton) return;
    setBoardControlsDisabled(true);
    boardControlStatus.textContent = 'uploading and building';
    boardControlStatus.classList.remove('error');
    try {
        const response = await fetch('/board/update-worker', {method: 'POST'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Board update failed');
        }
        updateBoardControlStatus(data);
        refreshBoardLog();
    } catch (error) {
        console.error(error);
        updateBoardControlStatus({status: 'error', message: error.message || 'update failed'});
    } finally {
        setBoardControlsDisabled(false);
    }
}

async function stopBoardWorker() {
    if (!stopBoardButton) return;
    setBoardControlsDisabled(true);
    boardControlStatus.textContent = 'stopping';
    boardControlStatus.classList.remove('error');
    try {
        const response = await fetch('/board/stop-worker', {method: 'POST'});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Board stop failed');
        }
        const count = Number(data.interrupted_tasks || 0);
        boardControlStatus.textContent = count ? `stopped, ${count} task(s) interrupted` : (data.message || 'stopped');
        boardControlStatus.classList.remove('error');
        refreshBoardLog();
    } catch (error) {
        console.error(error);
        updateBoardControlStatus({status: 'error', message: error.message || 'stop failed'});
    } finally {
        setBoardControlsDisabled(false);
    }
}

async function refreshBoardLog() {
    if (!boardLog || logRefreshInFlight) return;
    logRefreshInFlight = true;
    if (refreshLogButton) refreshLogButton.disabled = true;
    try {
        const response = await fetch('/board/worker-log?lines=160');
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Failed to read board log');
        }
        boardLog.textContent = data.text || 'Log is empty';
        boardLog.scrollTop = boardLog.scrollHeight;
    } catch (error) {
        boardLog.textContent = error.message || 'Failed to read board log';
    } finally {
        logRefreshInFlight = false;
        if (refreshLogButton) refreshLogButton.disabled = false;
    }
}

function updateBoardAge() {
    if (!latestBoardSeenAt) {
        boardLastSeen.textContent = '-';
        boardState.textContent = 'offline';
        boardState.classList.remove('online');
        return;
    }
    const age = Math.max(0, Math.round((Date.now() - latestBoardSeenAt) / 1000));
    boardLastSeen.textContent = `${age}s ago`;
    if (age > 5) {
        boardState.textContent = 'stale';
        boardState.classList.remove('online');
    } else {
        boardState.textContent = 'online';
        boardState.classList.add('online');
    }
}

function resetSelectedFiles() {
    selectedFiles.clear();
    selectedFileList = [];
    selectedFolderName = '';
}

folderInput.addEventListener('change', () => {
    resetSelectedFiles();
    const files = Array.from(folderInput.files || []).filter(isImage);
    for (const file of files) {
        const rel = relativePathFor(file);
        const item = {file, rel, url: URL.createObjectURL(file)};
        selectedFiles.set(rel, item);
        selectedFileList.push(item);
    }

    selectedCount.textContent = selectedFileList.length;
    uploadButton.disabled = selectedFileList.length === 0;
    if (selectedFileList.length === 0) {
        folderSummary.textContent = 'No supported images found';
        return;
    }

    selectedFolderName = selectedFileList[0].rel.replace(/\\/g, '/').split('/')[0]
        || selectedFileList[0].file.name;
    folderSummary.textContent = `${selectedFolderName} - ${selectedFileList.length} image(s)`;
});

uploadButton.addEventListener('click', async () => {
    if (selectedFileList.length === 0) return;

    uploadButton.disabled = true;
    uploadButton.textContent = 'Uploading';
    globalStatusMsg.textContent = 'Uploading source images to relay';
    const form = new FormData();
    form.append('folder_name', selectedFolderName);
    for (const item of selectedFileList) {
        form.append('files', item.file, item.file.name);
        form.append('relative_paths', item.rel);
    }

    try {
        const response = await fetch('/upload/source-folder', {method: 'POST', body: form});
        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || 'Upload failed');
        }
        batchIdLabel.textContent = data.batch_name || data.batch_id || '-';
        (data.tasks || []).forEach(updateTask);
        globalStatusMsg.textContent = `Queued ${data.image_count || 0} image(s)`;
    } catch (error) {
        console.error(error);
        globalStatusMsg.textContent = error.message || 'Upload failed';
    } finally {
        uploadButton.textContent = 'Upload Queue';
        uploadButton.disabled = selectedFileList.length === 0;
    }
});

clearErrorsButton.addEventListener('click', async () => {
    clearErrorsButton.disabled = true;
    try {
        await clearTasksByStatus('error');
    } catch (error) {
        console.error(error);
        globalStatusMsg.textContent = error.message || 'Failed to clear errors';
    } finally {
        clearErrorsButton.disabled = false;
    }
});

retryErrorsButton.addEventListener('click', async () => {
    retryErrorsButton.disabled = true;
    try {
        await retryErrorTasks();
    } catch (error) {
        console.error(error);
        globalStatusMsg.textContent = error.message || 'Failed to retry errors';
    } finally {
        retryErrorsButton.disabled = false;
    }
});

if (stopAllTasksButton) {
    stopAllTasksButton.addEventListener('click', stopAllTasks);
}

if (restartBoardButton) {
    restartBoardButton.addEventListener('click', restartBoardWorker);
}

if (updateBoardButton) {
    updateBoardButton.addEventListener('click', updateBoardWorker);
}

if (stopBoardButton) {
    stopBoardButton.addEventListener('click', stopBoardWorker);
}

if (refreshLogButton) {
    refreshLogButton.addEventListener('click', refreshBoardLog);
}

if (refreshHistoryButton) {
    refreshHistoryButton.addEventListener('click', loadHistory);
}

viewTabs.forEach((tab) => {
    tab.addEventListener('click', () => {
        const viewName = tab.dataset.view || 'live';
        window.history.replaceState(null, '', `#${viewName}`);
        setActiveView(viewName);
    });
});

window.addEventListener('DOMContentLoaded', () => {
    connectWebSocket();
    const initialView = ['live', 'history', 'logs'].includes(window.location.hash.slice(1))
        ? window.location.hash.slice(1)
        : 'live';
    setActiveView(initialView);
    setInterval(updateBoardAge, 1000);
    refreshBoardLog();
    setInterval(refreshBoardLog, 3000);
    loadHistory();
});
