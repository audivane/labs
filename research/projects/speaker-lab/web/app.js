'use strict';

const $ = id => document.getElementById(id);
const rate = 48000;
let defaults, config, model, rendered;
let modelRequest, timer;
const charts = createCharts();
initTheme(charts.draw);
const errors = new Map();

function report(key, error, retry) {
  if (error) errors.set(key, {message: error.message || String(error), retry});
  else errors.delete(key);
  const current = [...errors.values()].at(-1);
  $('error').hidden = !current;
  $('error').firstElementChild.textContent = current?.message || '';
  $('retry').hidden = !current?.retry;
  $('retry').onclick = current?.retry || null;
}
async function request(url, options) {
  if (options?.method === 'POST')
    options = {...options, headers:{...options.headers, 'X-Destination-Id':defaults.destination_id}};
  const response = await fetch(url, options);
  if (!response.ok) {
    const info = await response.json().catch(() => ({}));
    throw Error(info.error || response.statusText || 'Request failed');
  }
  return response;
}
function button(label, action) {
  const el = document.createElement('button');
  el.textContent = label;
  el.onclick = action;
  return el;
}
function toggle(parent, labels, index, change) {
  parent.replaceChildren(...labels.map((label, i) => {
    const el = button(label, () => {
      [...parent.children].forEach(b => b.setAttribute('aria-pressed', b === el));
      change(i);
    });
    el.setAttribute('aria-pressed', i === index);
    return el;
  }));
}
// Compute preferences belong to this run, outside the stored design and fit.
function withBackend(c) {
  return c.field === 'hybrid' ? {...c, field_backend:$('fieldBackend').value} : c;
}
let exportUrl;
window.addEventListener('pagehide', () => URL.revokeObjectURL(exportUrl));
function download(blob,name) {
  const anchor = document.createElement('a');
  URL.revokeObjectURL(exportUrl);
  exportUrl = URL.createObjectURL(blob);
  anchor.href = exportUrl;
  anchor.download = name;
  anchor.click();
}

// A recall replaces the design, and requests can finish after another edit.
// Read the current values at the point of use, including after an await.
const state = {
  get defaults() { return defaults; }, set defaults(value) { defaults = value; },
  get config() { return config; }, set config(value) { config = value; },
  get model() { return model; }, set model(value) { model = value; },
  get rendered() { return rendered; }, set rendered(value) { rendered = value; },
  get changingDestination() { return library.changingDestination; },
  get fitting() { return fit.fitting; },
  memories: {}, fitMode: 'standard', clip: undefined, renderRequest: undefined, pairRequest: undefined,
};
// These callbacks run on user input or request completion, after all panels are wired.
const services = {
  $, rate, button, toggle, charts, report, download, withBackend, controls, schedule,
  request: (...args) => request(...args),
  slots: () => slots(),
  cancelPair: () => cancelPair(),
  clearRender: () => clearRender(),
  updateCouplingControl: () => updateCouplingControl(),
};
const { audio, updateDrive, buildGraph, connectImpulse, stopFault, pause, resetRender, transportControls } =
  createPlayback(state, services);
const library = createLibrary(state, {...services, pause});
const { libraryControls, saving } = library;
const { telemetry, samples, clearRender, pairControl, cancelPair } =
  createRender(state, {...services, audio, resetRender, saving});
const fit = createFit(state, {...services, libraryControls});
const { makeFit, updateCompute, updateCouplingControl } = fit;
const { init, edit, apply, slots } =
  createDesign(state, {
    ...services, updateDrive, pairControl, updateCompute, updateCouplingControl,
    choiceValues: fit.choiceValues, renderChoices: fit.renderChoices,
    destinationStatus: library.destinationStatus, refreshLibrary: library.refreshLibrary,
  });

function controls() {
  const {fitting, changingDestination, renderRequest, pairRequest, clip} = state;
  if (config) $('makeFit').disabled = Boolean(fitting || renderRequest || pairRequest ||
    config.tier !== 'physical' || defaults.nam || config.supply === 'shared' || config.tweeter === 'physical');
  $('render').disabled = changingDestination || !(clip && config) || Boolean(fitting || renderRequest || pairRequest);
  pairControl();
  transportControls();
}
function schedule(delay = 180) {
  clearTimeout(timer);
  modelRequest?.abort();
  modelRequest = new AbortController();
  report('model');
  if (!saving.has('target')) $('targetStatus').textContent = '';
  $('status').textContent = 'Updating';
  $('status').classList.remove('ready');
  $('csv').disabled = $('saveTarget').disabled = true;
  timer = setTimeout(loadModel,delay,modelRequest.signal);
}
async function loadModel(signal) {
  try {
    // The plot/preview room stays nominal geometric; hybrid field is offline-only.
    const response = await request('/model',{method:'POST',signal,
      headers:{'Content-Type':'application/json'},body:JSON.stringify({...config,field:'geometric'})});
    const next = await response.json();
    if (signal.aborted) return;
    if (!next.hz?.length || ![2,4].includes(next.ir?.length)) throw Error('Incomplete model response');
    model = next;
    if (playing === 'preview') connectImpulse();
    $('status').textContent = 'Ready';
    $('status').classList.add('ready');
    $('csv').disabled = !model.target_csv;
    libraryControls();
  } catch(e) {
    if (signal.aborted) return;
    model = null;
    if (playing === 'preview') pause();
    $('status').textContent = 'Unavailable';
    report('model',e,() => schedule(0));
  }
  controls();
  charts.show(model);
  updateCompute();
}

$('csv').onclick = () => download(new Blob([model.target_csv],{type:'text/csv'}),'audivane-target.csv');
$('portable').onclick = async function saveDesigner() {
  try {
    report('portable', null);
    download(await (await request('/portable')).blob(), 'Speaker-Lab.html');
  } catch (error) {
    report('portable', error, saveDesigner);
  }
};
telemetry();
init();
