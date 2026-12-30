'use strict';

function createFit(state, { $, request, report, download, withBackend, controls, slots,
    clearRender, libraryControls }) {
  const renderChoices = {
    supply: [['independent','Independent supplies'],['shared','Shared supply']],
    tweeter: [['flat','Flat tweeter'],['physical','Physical tweeter']],
    field: [['geometric','Geometric room'],['hybrid','Hybrid field']],
  };
  const sharedAmps = ['pp','ss','set','set_tube'];
  let fitting = false;
  async function makeFit() {
    if (!state.config || state.config.supply === 'shared' || state.config.tweeter === 'physical') return;
    if (fitting || state.renderRequest || state.pairRequest) return;
    fitting = true;
    controls();
    report('fit');
    updateCouplingControl();
    try {
      const response = await request('/fit', {method:'POST', body:JSON.stringify(state.config),
        headers:{'Content-Type':'application/json','X-Fit-Mode':state.fitMode,
          ...(state.fitMode === 'thermal' ? {'X-Fit-Workers':$('fitWorkers').value} : {})}});
      Object.assign(state.defaults, await response.json());
      if (!$('coupling').querySelector('[value=fitted]'))
        $('coupling').add(new Option('Fitted (experimental)','fitted'));
      for (const id of ['A','B']) {
        if (state.memories[id]?.coupling === 'fitted') delete state.memories[id];
      }
      // Keep any room and placement edits made while the teacher was rendering.
      if (state.config.tier === 'physical' && canUseFit()) state.config.coupling = 'fitted';
      updateCouplingControl();
      slots();
      clearRender();
    } catch(e) {
      report('fit',e,makeFit);
    } finally {
      fitting = false;
      controls();
      updateCouplingControl();
    }
  }
  $('makeFit').onclick = makeFit;
  $('saveFit').onclick = async () => {
    try {
      const response = await request('/fit');
      const blob = await response.blob();
      if (JSON.parse(await blob.text()).sha256 !== state.defaults.fit_id)
        throw Error('Fit changed. Reload the page before downloading.');
      download(blob,'speaker-fit.json');
      report('fit');
    } catch(e) { report('fit',e); }
  };
  $('nativeFit').onclick = async () => {
    const button = $('nativeFit');
    button.disabled = true;
    try {
      const response = await request('/native', {method:'POST', body:JSON.stringify(withBackend(state.config)),
        headers:{'Content-Type':'application/json','X-Fit-Id':state.defaults.fit_id}});
      download(await response.blob(),'speaker-native.json');
      report('fit');
    } catch (e) { report('fit',e); }
    finally { button.disabled = false; }
  };
  function canUseFit() {
    return state.defaults.fit_config && state.config.supply !== 'shared' && state.config.tweeter !== 'physical' &&
      state.defaults.fit_fields.every(k => state.config[k] === state.defaults.fit_config[k]);
  }
  function choiceValues(key) {
    return state.defaults?.choices?.[key]?.length ? state.defaults.choices[key] : renderChoices[key].map(([value]) => value);
  }
  function canShareSupply() {
    return state.config.tier === 'physical' && ['coupled','fitted'].includes(state.config.coupling) &&
      sharedAmps.includes(state.config.amp) && !state.defaults?.nam;
  }
  function canPhysicalTweeter() {
    return state.config.tier === 'physical' && ['coupled','fitted'].includes(state.config.coupling) &&
      state.config.crossover_hz > 0 && !state.defaults?.nam;
  }
  // Full-render-only options fall back to their first choice whenever their
  // availability is lost (amp, tier, coupling, crossover or BRIR changes).
  function normalizeRenderOptions() {
    if (!state.config) return;
    for (const key of ['supply','tweeter','field'])
      if (!choiceValues(key).includes(state.config[key])) state.config[key] = choiceValues(key)[0];
    if (state.config.supply === 'shared' && !canShareSupply()) state.config.supply = 'independent';
    if (state.config.tweeter === 'physical' && !canPhysicalTweeter()) state.config.tweeter = 'flat';
    if (state.config.field === 'hybrid' && state.defaults?.binaural) state.config.field = 'geometric';
    const disabled = {supply:['shared',!canShareSupply()], tweeter:['physical',!canPhysicalTweeter()],
      field:['hybrid',Boolean(state.defaults?.binaural)]};
    for (const key of ['supply','tweeter','field']) {
      const select = $(key);
      if (!select?.options.length) continue;
      select.value = state.config[key];
      const [value,off] = disabled[key];
      const option = select.querySelector('option[value="'+value+'"]');
      if (option) option.disabled = off;
    }
    const fitSelect = $('fitMode');
    if (fitSelect) fitSelect.value = state.fitMode;
  }
  function updateCompute() {
    const info = state.model?.compute;
    const hybrid = state.config.field === 'hybrid' && !state.defaults.binaural;
    const active = hybrid && state.config.wet > 0 && state.config.absorption < 1;
    const backend = $('fieldBackend'), workers = $('fitWorkers');
    $('fieldBackendWrap').hidden = !hybrid;
    backend.options[1].disabled = !info?.field_gpu_available;
    if (info && !info.field_gpu_available) backend.value = 'cpu';
    backend.disabled = !info?.field_gpu_available || !active;
    $('fitWorkersWrap').hidden = $('fitModeWrap').hidden || state.fitMode !== 'thermal';
    workers.options[1].disabled = info?.recovery_workers !== 2;
    if (info && workers.options[1].disabled) workers.value = '1';
    workers.disabled = $('fitMode').disabled || workers.options[1].disabled;
    const gpu = info?.field_gpu_available ? '1 GPU available for hybrid field' : 'Hybrid field GPU unavailable';
    $('computeInfo').textContent = info ? [
      info.render_workers+' CPU worker per render or standard fit',
      info.recovery_workers === 2 ? 'Up to 2 for recovery fitting' : '1 for recovery fitting',
      gpu, hybrid && !active ? 'Field bypassed with dry sound or full absorption' : ''
    ].filter(Boolean).join(' · ') : '';
  }
  function updateCouplingControl() {
    const physical = state.config.tier === 'physical' && !state.defaults.nam;
    const select = $('coupling');
    const previous = state.config.coupling;
    for (const option of select.options) {
      option.disabled = option.value === 'coupled' ? !physical :
        option.value === 'fitted' && !(physical && canUseFit());
    }
    if (previous === 'fitted' && !canUseFit()) state.config.coupling = 'coupled';
    if (!physical) state.config.coupling = 'fixed';
    select.value = state.config.coupling;
    normalizeRenderOptions();
    // Normalizing can demote a stale fitted selection; refresh the fitted option.
    for (const option of select.options)
      if (option.value === 'fitted') option.disabled = !(physical && canUseFit());
    if (state.config.coupling === 'fitted' && !canUseFit()) state.config.coupling = 'coupled';
    select.value = state.config.coupling;
    normalizeRenderOptions();
    const fitted = state.config.coupling === 'fitted';
    let hint = state.defaults.nam ? 'NAM uses a fixed load.'
      : !physical ? 'Choose Physical for load feedback.'
      : fitted ? 'Room edits keep this fit.'
      : state.config.coupling === 'fixed' ? 'Cold driver impedance.'
      : state.config.supply === 'shared' && state.config.amp === 'set' ? 'Regulated SET has no shared sag.'
      : state.config.supply === 'shared' || state.config.tweeter === 'physical' ? 'Fitting requires independent supplies and a flat tweeter.'
      : state.config.amp === 'ideal' ? 'Ideal source holds terminal voltage.'
      : 'Motion and heat affect the load.';
    if (state.config.field === 'hybrid') hint += ' Hybrid bass in full render only.';
    if (previous === 'fitted' && !fitted) hint = 'Design changed. Fit disabled. '+hint;
    $('couplingHint').textContent = hint;
    $('fitPeak').hidden = !fitted;
    $('fitPeak').textContent = fitted ? 'Max input peak '+state.defaults.fit_peak : '';
    const fitUnavailable = state.config.supply === 'shared' || state.config.tweeter === 'physical';
    $('fitModeWrap').hidden = !physical;
    $('fitMode').disabled = fitting || fitUnavailable;
    updateCompute();
    $('makeFit').hidden = !physical;
    $('makeFit').disabled = Boolean(fitting || state.renderRequest || state.pairRequest || !physical || fitUnavailable);
    $('makeFit').title = fitUnavailable ? 'Fitting is unavailable for a shared supply or physical tweeter.' : '';
    $('makeFit').textContent = fitting ? 'Fitting…' : state.defaults.fit_config ? 'Refit this design' : 'Fit this design';
    $('saveFit').hidden = !state.defaults.fit_config;
    $('nativeFit').hidden = $('nativeInfo').hidden = !fitted || state.defaults.binaural;
    $('nativeInfo').textContent = state.defaults.calibrated
      ? '48 kHz stereo · Includes room and neutral Roomcal EQ. Disable duplicate EQ.'
      : '48 kHz stereo · Includes room, no destination EQ.';
    $('fitDesign').hidden = !state.defaults.fit_config || fitted;
    $('fitDesign').disabled = fitting;
    libraryControls();
  }

  return {makeFit, choiceValues, renderChoices, updateCompute, updateCouplingControl,
    get fitting() { return fitting; }};
}
