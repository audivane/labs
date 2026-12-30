'use strict';

function createRender(state, { $, rate, request, report, download, withBackend, controls,
    audio, resetRender, saving }) {
  const stats = [
    ['peak_excursion_mm','Peak excursion','mm'], ['mean_power_w','Mean power','W'],
    ['peak_temp_rise_c','Temp rise','°C'], ['peak_pressure_pa','Peak pressure','Pa'],
    ['attenuation_db','Attenuation','dB'],
  ];
  const coupledStats = [
    ['peak_terminal_v','Peak terminal','V'], ['peak_load_a','Peak load','A'],
    ['max_kcl_a','Current mismatch','A'], ['solver_rate','Solver rate','Hz'],
    ['tw_peak_temp_rise_c','Tweeter temp rise','°C'], ['tw_peak_excursion_mm','Tweeter excursion','mm'],
  ];
  function telemetry(data, mode = state.config?.coupling) {
    // Coupled cells only for a coupled render; fitted never gets fabricated solver telemetry.
    const showTreble = state.config?.tweeter === 'physical' && state.config.crossover_hz > 0;
    const list = mode === 'coupled' ? [...stats, ...coupledStats.filter(([key]) => showTreble || !key.startsWith('tw_'))] :
      mode === 'fitted' ? stats.filter(([name]) => name === 'attenuation_db') : stats;
    $('telemetry').classList.toggle('coupled',mode === 'coupled');
    $('telemetry').replaceChildren(...list.map(([key,name,unit]) => {
      const cell = document.createElement('div');
      const label = document.createElement('small');
      const value = document.createElement('output');
      label.textContent = name;
      value.textContent = Number.isFinite(data?.[key]) ? +data[key].toPrecision(4)+' '+unit : '· · ·';
      cell.append(label,value);
      return cell;
    }));
  }
  function clearRender() {
    if (!saving.has('speaker')) $('speakerStatus').textContent = '';
    state.renderRequest?.abort();
    state.renderRequest = null;
    resetRender();
    state.rendered = null;
    report('render');
    $('renderStatus').textContent = 'First 12 seconds';
    telemetry();
    controls();
  }
  function samples(input) {
    const length = Math.min(input.length,12*rate);
    const out = new Float32Array(2*length);
    const l = input.getChannelData(0);
    const r = input.numberOfChannels === 1 ? l : input.getChannelData(1);
    for (let i=0; i<length; i++) {
      out[i*2] = l[i];
      out[i*2+1] = r[i];
    }
    return out;
  }
  function renderClip(endpoint, design, signal) {
    const settings = endpoint === '/pair'
      ? {A:withBackend(design.A), B:withBackend(design.B)} : withBackend(design);
    return request(endpoint, {method:'POST', signal, body:samples(state.clip),
      headers:{'Content-Type':'application/octet-stream','X-Config':JSON.stringify(settings),'X-Fit-Id':state.defaults.fit_id || ''}});
  }
  function pairControl() {
    $('pair').disabled = state.changingDestination || !state.clip || !state.memories.A || !state.memories.B || Boolean(state.fitting || state.renderRequest || state.pairRequest);
    $('pair').textContent = state.pairRequest ? 'Matching A/B…' : 'Save matched A/B ↓';
  }
  function cancelPair() {
    state.pairRequest?.abort();
    state.pairRequest = null;
    report('pair');
    controls();
  }
  async function savePair() {
    report('pair');
    state.pairRequest = new AbortController();
    const {signal} = state.pairRequest;
    controls();
    try {
      const response = await renderClip('/pair', state.memories, signal);
      const blob = await response.blob();
      if (!signal.aborted) download(blob, 'audivane-matched-pair.zip');
    } catch (error) {
      if (!signal.aborted) report('pair', error, savePair);
    } finally {
      if (!signal.aborted) {
        state.pairRequest = null;
        controls();
      }
    }
  }
  async function render() {
    const mode = state.config.coupling;
    clearRender();
    state.renderRequest = new AbortController();
    const {signal} = state.renderRequest;
    controls();
    $('renderStatus').textContent = 'Rendering…';
    try {
      const response = await renderClip('/render', state.config, signal);
      const data = JSON.parse(response.headers.get('X-Telemetry') || '{}');
      const blob = await response.blob();
      if (signal.aborted) return;
      const decoded = await audio().decodeAudioData(await blob.arrayBuffer());
      if (signal.aborted) return;
      state.rendered = {blob,buffer:decoded};
      telemetry(data, mode);
      $('renderStatus').textContent = 'Ready · '+decoded.duration.toFixed(2)+' s';
    } catch(e) {
      if (signal.aborted) return;
      report('render',e,render);
      $('renderStatus').textContent = 'Render failed';
    } finally {
      if (!signal.aborted) {
        state.renderRequest = null;
        controls();
      }
    }
  }
  $('pair').onclick = savePair;
  $('render').onclick = render;
  $('wav').onclick = () => download(state.rendered.blob,'audivane-'+state.config.amp+'-'+state.config.tier+'.wav');

  return {telemetry, samples, clearRender, pairControl, cancelPair};
}
