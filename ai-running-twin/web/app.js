const ui = {
  connectionPill: document.querySelector('#connectionPill'),
  connectionText: document.querySelector('#connectionText'),
  runSelect: document.querySelector('#runSelect'),
  speedSelect: document.querySelector('#speedSelect'),
  startButton: document.querySelector('#startButton'),
  pauseButton: document.querySelector('#pauseButton'),
  stepButton: document.querySelector('#stepButton'),
  resetButton: document.querySelector('#resetButton'),
  runDuration: document.querySelector('#runDuration'),
  runDistance: document.querySelector('#runDistance'),
  sampleCount: document.querySelector('#sampleCount'),
  roundTrip: document.querySelector('#roundTrip'),
  controlNote: document.querySelector('#controlNote'),
  watchTime: document.querySelector('#watchTime'),
  actualHr: document.querySelector('#actualHr'),
  paceValue: document.querySelector('#paceValue'),
  distanceValue: document.querySelector('#distanceValue'),
  cadenceValue: document.querySelector('#cadenceValue'),
  predictedHr: document.querySelector('#predictedHr'),
  futureHr: document.querySelector('#futureHr'),
  modelStatus: document.querySelector('#modelStatus'),
  actionBanner: document.querySelector('#actionBanner'),
  actionText: document.querySelector('#actionText'),
  actionReason: document.querySelector('#actionReason'),
  progressFill: document.querySelector('#progressFill'),
  elapsedValue: document.querySelector('#elapsedValue'),
  forecastTarget: document.querySelector('#forecastTarget'),
  inferenceLatency: document.querySelector('#inferenceLatency'),
  forecastError: document.querySelector('#forecastError'),
  chart: document.querySelector('#heartChart'),
};

const state = {
  run: null,
  index: 0,
  sessionId: null,
  playing: false,
  busy: false,
  timer: null,
  actualPoints: [],
  predictionPoints: [],
  responses: [],
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed: ${response.status}`);
  return data;
}

function formatDuration(seconds) {
  const value = Math.max(0, Math.round(Number(seconds) || 0));
  const minutes = Math.floor(value / 60);
  return `${String(minutes).padStart(2, '0')}:${String(value % 60).padStart(2, '0')}`;
}

function formatPace(speedKmh) {
  if (!speedKmh || speedKmh < 1) return '--:--';
  const milesPerHour = speedKmh * 0.621371;
  const totalSeconds = Math.round(3600 / milesPerHour);
  return `${Math.floor(totalSeconds / 60)}:${String(totalSeconds % 60).padStart(2, '0')}`;
}

function displayRunName(filename) {
  const match = filename.match(/(\d{4})-(\d{2})-(\d{2})/);
  if (!match) return filename;
  return new Date(`${match[1]}-${match[2]}-${match[3]}T12:00:00`).toLocaleDateString(undefined, {
    month: 'long', day: 'numeric', year: 'numeric',
  });
}

async function initialize() {
  try {
    await api('/health');
    ui.connectionPill.classList.add('connected');
    ui.connectionText.textContent = 'Connected';
    const { runs } = await api('/api/runs');
    if (!runs.length) throw new Error('No Garmin CSV files found in data/garmin.');
    ui.runSelect.innerHTML = runs.map(name => `<option value="${name}">${displayRunName(name)}</option>`).join('');
    await loadSelectedRun();
  } catch (error) {
    showError(error);
  }
}

async function loadSelectedRun() {
  await stopAndCloseSession();
  setControlsDisabled(true);
  ui.controlNote.textContent = 'Loading recorded watch data…';
  try {
    state.run = await api(`/api/runs/${encodeURIComponent(ui.runSelect.value)}`);
    resetState();
    ui.runDuration.textContent = formatDuration(state.run.duration_seconds);
    ui.runDistance.textContent = `${(state.run.distance_m / 1609.344).toFixed(2)} mi`;
    ui.sampleCount.textContent = `0 / ${state.run.measurements.length}`;
    ui.controlNote.textContent = 'Ready. Start automatic playback or advance one sample at a time.';
    setControlsDisabled(false);
    drawChart();
  } catch (error) {
    showError(error);
  }
}

function resetState() {
  state.index = 0;
  state.sessionId = null;
  state.playing = false;
  state.busy = false;
  state.actualPoints = [];
  state.predictionPoints = [];
  state.responses = [];
  clearTimeout(state.timer);
  ui.actualHr.textContent = '--';
  ui.paceValue.textContent = '--:--';
  ui.distanceValue.textContent = '0.00';
  ui.cadenceValue.textContent = '--';
  ui.predictedHr.textContent = '--';
  ui.futureHr.textContent = '--';
  ui.roundTrip.textContent = '-- ms';
  ui.modelStatus.textContent = 'WAITING';
  ui.actionBanner.className = 'action-banner waiting';
  ui.actionText.textContent = 'Collecting 30 seconds';
  ui.actionReason.textContent = 'The phone needs three complete sensor bins.';
  ui.progressFill.style.width = '0%';
  ui.elapsedValue.textContent = '00:00';
  ui.forecastTarget.textContent = 'Waiting for data';
  ui.inferenceLatency.textContent = '-- ms';
  ui.forecastError.textContent = '-- BPM';
  updateButtons();
}

async function ensureSession() {
  if (state.sessionId) return;
  const payload = {
    session_id: `gui-${state.run.workout_id}-${Date.now()}`,
    forecaster: 'adaptive',
  };
  const session = await api('/sessions', { method: 'POST', body: JSON.stringify(payload) });
  state.sessionId = session.session_id;
  ui.modelStatus.textContent = 'CONNECTED';
}

async function sendNextSample() {
  if (state.busy || !state.run || state.index >= state.run.measurements.length) return false;
  state.busy = true;
  updateButtons();
  try {
    await ensureSession();
    const sample = state.run.measurements[state.index];
    updateActual(sample);
    const modelSample = {
      timestamp: sample.timestamp,
      heart_rate: sample.heart_rate,
      speed: sample.speed,
      altitude: sample.altitude,
    };
    const started = performance.now();
    const response = await api(`/sessions/${encodeURIComponent(state.sessionId)}/measurements`, {
      method: 'POST', body: JSON.stringify(modelSample),
    });
    const roundTrip = performance.now() - started;
    ui.roundTrip.textContent = `${roundTrip.toFixed(1)} ms`;
    response.forecasts.forEach(event => updateForecast(event, roundTrip));
    state.index += 1;
    updateProgress(sample);
    drawChart();
    if (state.index >= state.run.measurements.length) await finishRun();
    return true;
  } catch (error) {
    state.playing = false;
    showError(error);
    return false;
  } finally {
    state.busy = false;
    updateButtons();
  }
}

function updateActual(sample) {
  ui.watchTime.textContent = new Date(sample.timestamp * 1000).toLocaleTimeString([], { hour12: false });
  ui.actualHr.textContent = Math.round(sample.heart_rate);
  ui.paceValue.textContent = formatPace(sample.speed);
  ui.distanceValue.textContent = (sample.distance_m / 1609.344).toFixed(2);
  ui.cadenceValue.textContent = sample.cadence > 0 ? Math.round(sample.cadence) : '--';
  state.actualPoints.push({ x: sample.elapsed_seconds, y: sample.heart_rate });
}

function updateForecast(event, roundTrip) {
  const key = `${event.segment_id}:${Number(event.target_time).toFixed(3)}`;
  const actualFuture = state.run.truth[key];
  ui.predictedHr.textContent = event.predicted_hr.toFixed(1);
  ui.futureHr.textContent = actualFuture == null ? '--' : Number(actualFuture).toFixed(1);
  ui.modelStatus.textContent = 'LIVE';
  ui.actionBanner.className = `action-banner ${event.action}`;
  ui.actionText.textContent = event.action.replace('-', ' ');
  ui.actionReason.textContent = event.reason;
  ui.forecastTarget.textContent = new Date(event.target_time * 1000).toLocaleTimeString([], { hour12: false });
  ui.inferenceLatency.textContent = `${event.inference_latency_ms.toFixed(3)} ms`;
  ui.forecastError.textContent = actualFuture == null ? '-- BPM' : `${Math.abs(event.predicted_hr - actualFuture).toFixed(1)} BPM`;
  state.predictionPoints.push({
    x: event.target_time - state.run.measurements[0].timestamp,
    y: event.predicted_hr,
  });
  state.responses.unshift({ event, actualFuture, roundTrip });
  state.responses = state.responses.slice(0, 7);
  renderEvents();
}

function renderEvents() {
  // Detailed responses remain in memory for debugging; the UI shows only the latest result.
}

function updateProgress(sample) {
  const percent = state.run.measurements.length <= 1 ? 100 : state.index / state.run.measurements.length * 100;
  ui.progressFill.style.width = `${percent}%`;
  ui.elapsedValue.textContent = formatDuration(sample.elapsed_seconds);
  ui.sampleCount.textContent = `${state.index} / ${state.run.measurements.length}`;
}

async function finishRun() {
  state.playing = false;
  clearTimeout(state.timer);
  if (state.sessionId) {
    const response = await api(`/sessions/${encodeURIComponent(state.sessionId)}/finish`, {
      method: 'POST', body: '{}',
    });
    response.forecasts.forEach(event => updateForecast(event, 0));
    state.sessionId = null;
  }
  ui.controlNote.textContent = 'Run complete. Reset to replay it.';
  ui.modelStatus.textContent = 'COMPLETE';
  updateButtons();
}

async function startAutomatic() {
  if (!state.run || state.index >= state.run.measurements.length) return;
  state.playing = true;
  ui.controlNote.textContent = 'Automatic watch stream is running.';
  updateButtons();
  await automaticTick();
}

async function automaticTick() {
  if (!state.playing) return;
  const before = state.index;
  const sent = await sendNextSample();
  if (!sent || !state.playing || state.index >= state.run.measurements.length) return;
  const speed = Number(ui.speedSelect.value);
  const current = state.run.measurements[Math.max(0, state.index - 1)];
  const next = state.run.measurements[state.index];
  const delay = speed === 0 ? 0 : Math.max(12, (next.timestamp - current.timestamp) * 1000 / speed);
  if (state.index === before) return;
  state.timer = setTimeout(automaticTick, delay);
}

function pauseAutomatic() {
  state.playing = false;
  clearTimeout(state.timer);
  ui.controlNote.textContent = 'Paused. Continue automatically or use Next sample.';
  updateButtons();
}

async function resetRun() {
  await stopAndCloseSession();
  resetState();
  ui.sampleCount.textContent = `0 / ${state.run.measurements.length}`;
  ui.controlNote.textContent = 'Run reset and ready.';
  drawChart();
}

async function stopAndCloseSession() {
  state.playing = false;
  clearTimeout(state.timer);
  if (state.sessionId) {
    try {
      await api(`/sessions/${encodeURIComponent(state.sessionId)}/finish`, { method: 'POST', body: '{}' });
    } catch (_) {
      // A reset should remain usable if a previous session was already closed.
    }
    state.sessionId = null;
  }
}

function updateButtons() {
  const finished = !state.run || state.index >= state.run.measurements.length;
  ui.startButton.disabled = state.playing || state.busy || finished;
  ui.pauseButton.disabled = !state.playing;
  ui.stepButton.disabled = state.playing || state.busy || finished;
  ui.resetButton.disabled = state.busy || !state.run;
  ui.runSelect.disabled = state.playing || state.busy;
}

function setControlsDisabled(disabled) {
  [ui.runSelect, ui.speedSelect, ui.startButton, ui.pauseButton, ui.stepButton, ui.resetButton]
    .forEach(control => { control.disabled = disabled; });
}

function showError(error) {
  console.error(error);
  ui.connectionPill.classList.remove('connected');
  ui.connectionText.textContent = 'Disconnected';
  ui.controlNote.textContent = error.message;
  ui.modelStatus.textContent = 'ERROR';
}

function drawChart() {
  const canvas = ui.chart;
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * ratio));
  canvas.height = Math.max(1, Math.round(rect.height * ratio));
  const context = canvas.getContext('2d');
  context.scale(ratio, ratio);
  const width = rect.width;
  const height = rect.height;
  const pad = { left: 42, right: 14, top: 18, bottom: 28 };
  context.clearRect(0, 0, width, height);

  const duration = state.run?.duration_seconds || 1;
  const allY = [...state.actualPoints, ...state.predictionPoints].map(point => point.y);
  const minY = allY.length ? Math.max(40, Math.floor(Math.min(...allY) / 10) * 10 - 10) : 60;
  const maxY = allY.length ? Math.min(240, Math.ceil(Math.max(...allY) / 10) * 10 + 10) : 200;
  const plotWidth = width - pad.left - pad.right;
  const plotHeight = height - pad.top - pad.bottom;
  const x = value => pad.left + value / duration * plotWidth;
  const y = value => pad.top + (maxY - value) / Math.max(1, maxY - minY) * plotHeight;

  context.font = '12px system-ui';
  context.fillStyle = '#728a9c';
  context.strokeStyle = '#1c3040';
  context.lineWidth = 1;
  for (let i = 0; i <= 4; i += 1) {
    const value = minY + (maxY - minY) * i / 4;
    const py = y(value);
    context.beginPath(); context.moveTo(pad.left, py); context.lineTo(width - pad.right, py); context.stroke();
    context.fillText(Math.round(value), 8, py + 4);
  }
  context.fillText('0:00', pad.left, height - 7);
  context.fillText(formatDuration(duration), width - pad.right - 36, height - 7);

  drawSeries(context, state.actualPoints, x, y, '#ff5368', 2);
  drawSeries(context, state.predictionPoints, x, y, '#42d9e8', 2.4);
}

function drawSeries(context, points, x, y, color, width) {
  if (!points.length) return;
  context.beginPath();
  points.forEach((point, index) => {
    const px = x(point.x); const py = y(point.y);
    if (index === 0) context.moveTo(px, py); else context.lineTo(px, py);
  });
  context.strokeStyle = color;
  context.lineWidth = width;
  context.lineJoin = 'round';
  context.lineCap = 'round';
  context.stroke();
}

ui.runSelect.addEventListener('change', loadSelectedRun);
ui.startButton.addEventListener('click', startAutomatic);
ui.pauseButton.addEventListener('click', pauseAutomatic);
ui.stepButton.addEventListener('click', sendNextSample);
ui.resetButton.addEventListener('click', resetRun);
window.addEventListener('resize', drawChart);

initialize();
