'use strict';

function createLibrary(state, { $, request, download, withBackend, pause, cancelPair,
    clearRender, controls, updateCouplingControl, slots, schedule }) {
  let loadingLibrary = false, changingDestination = false;
  const saving = new Set();

  function destinationStatus() {
    $('cal').textContent = state.defaults.calibrated ? 'Destination EQ on' :
      state.defaults.headphone_eq ? 'Headphone EQ on' : 'No destination EQ';
    const kind = state.defaults.destination.startsWith('HRTF') ? 'HRTF' : 'BRIR';
    $('ears').textContent = state.defaults.binaural ? kind+' replaces room in playback' : 'Stereo';
    $('activeDestination').textContent = 'Active · ' + (state.defaults.destination || 'Simulated room');
  }

  function libraryControls() {
    const option = $('destination').selectedOptions[0];
    const binaural = ['brir','hrtf'].includes(option?.dataset.kind);
    const busy = changingDestination || loadingLibrary;
    $('refreshLibrary').disabled = busy;
    $('destination').disabled = busy || $('destination').options.length < 2;
    $('headphoneWrap').hidden = !binaural;
    $('headphone').disabled = busy || !binaural || $('headphone').options.length < 2;
    $('useDestination').disabled = busy || !option?.value;
    $('clearDestination').disabled = busy || !state.defaults.destination;
    $('saveTarget').disabled = $('csv').disabled || saving.has('target');
    $('saveSpeaker').disabled = changingDestination || saving.has('speaker') || state.fitting ||
      state.defaults.binaural || state.config?.coupling !== 'fitted';
    const offline = state.config?.tier === 'physical' && state.config.coupling === 'coupled' && !state.defaults.nam;
    $('physicalExport').hidden = !offline || state.defaults.binaural;
    $('physicalFactor').disabled = $('downloadPhysical').disabled = $('savePhysical').disabled =
      !offline || state.defaults.binaural || changingDestination || saving.has('physical');
    $('physicalInfo').textContent = 'Full track · 48 kHz stereo · No fit required. ' +
      (state.defaults.calibrated ? 'Includes room and neutral Roomcal EQ. Disable duplicate EQ.' : 'Includes simulated room.');
    $('speakerHint').textContent = state.defaults.binaural ? 'Clear the binaural destination to save a speaker model to DSP.' :
      state.defaults.nam ? 'A NAM device cannot be saved as a DSP speaker model.' :
      state.config?.tier !== 'physical' || state.config.coupling === 'fixed' ? 'Choose Physical and Coupled solver for offline export, or fit for live DSP.' :
      state.config.coupling !== 'fitted' ? 'For live DSP, fit the design or load a matching fit.' : '';
  }

  function destinationNote() {
    const kind = $('destination').selectedOptions[0]?.dataset.kind;
    $('destinationNote').textContent = kind === 'roomcal' ?
      'Use an uncorrected stereo session. Disable duplicate EQ during playback.' :
      kind ? 'The measured response replaces the simulated room. Use headphone EQ only once.' :
      'Use a saved Roomcal session or a four-channel 48 kHz response from your library.';
  }

  async function refreshLibrary() {
    loadingLibrary = true;
    libraryControls();
    try {
      const items = await (await request('/library')).json();
      for (const id of ['destination','headphone']) {
        const select = $(id);
        const selected = select.value;
        const options = items.filter(item => (item.kind === 'headphone') === (id === 'headphone'))
          .map(item => {
            const prefix = item.kind === 'roomcal' ? 'Roomcal' : item.kind.toUpperCase();
            const option = new Option((id === 'headphone' ? '' : prefix+' · ') + item.name, item.id);
            option.dataset.kind = item.kind;
            return option;
          });
        const prompt = id === 'headphone' ? 'No headphone EQ' :
          options.length ? 'Choose a destination…' : 'No saved destinations';
        select.replaceChildren(new Option(prompt, ''), ...options);
        if (options.some(opt => opt.value === selected)) select.value = selected;
      }
      destinationNote();
    } catch (error) {
      $('destinationNote').textContent = error.message;
    } finally {
      loadingLibrary = false;
      libraryControls();
    }
  }

  async function changeDestination(clear) {
    const selection = {id:clear ? '' : $('destination').value};
    if (!clear && !$('headphoneWrap').hidden) selection.headphone = $('headphone').value;
    changingDestination = true;
    pause();
    cancelPair();
    clearRender();
    libraryControls();
    $('destinationNote').textContent = clear ? 'Clearing…' : 'Preparing destination…';
    try {
      const response = await request('/destination', {method:'POST', body:JSON.stringify(selection),
        headers:{'Content-Type':'application/json'}});
      Object.assign(state.defaults, await response.json());
      if (clear) $('destination').value = $('headphone').value = '';
      destinationStatus();
      destinationNote();
      state.model = null;
      updateCouplingControl();
      slots();
      schedule(0);
    } catch (error) {
      $('destinationNote').textContent = error.message;
    } finally {
      changingDestination = false;
      libraryControls();
      controls();
    }
  }

  async function saveLibrary(kind, downloadModel = false) {
    saving.add(kind);
    libraryControls();
    const status = $(kind+'Status');
    status.textContent = downloadModel ? 'Preparing model…' : 'Saving…';
    try {
      const settings = kind === 'target' ? state.config : withBackend(state.config);
      const body = kind === 'physical' ? {...settings, factor:Number($('physicalFactor').value)} : settings;
      const response = await request(downloadModel ? '/physical' : '/library/'+kind, {method:'POST',
        body:JSON.stringify(body),
        headers:{'Content-Type':'application/json','X-Fit-Id':state.defaults.fit_id || ''}});
      if (downloadModel) {
        download(await response.blob(), 'speaker-physical.json');
        status.textContent = 'Physical model ready for offline rendering.';
        return;
      }
      const {name} = await response.json();
      status.textContent = 'Saved '+name+' · '+(kind === 'target' ?
        'Choose it in Roomcal’s Design view.' : kind === 'physical' ?
        'Use it for offline rendering in DSP.' : 'Choose it in DSP’s Speaker Lab.');
    } catch (error) {
      status.textContent = error.message;
    } finally {
      saving.delete(kind);
      libraryControls();
    }
  }

  $('refreshLibrary').onclick = refreshLibrary;
  $('destination').onchange = () => {
    $('headphone').value = '';
    libraryControls();
    destinationNote();
  };
  $('useDestination').onclick = () => changeDestination(false);
  $('clearDestination').onclick = () => changeDestination(true);
  $('saveTarget').onclick = () => saveLibrary('target');
  $('downloadPhysical').onclick = () => saveLibrary('physical', true);
  $('savePhysical').onclick = () => saveLibrary('physical');
  $('saveSpeaker').onclick = () => saveLibrary('speaker');

  return {destinationStatus, refreshLibrary, libraryControls, saving,
    get changingDestination() { return changingDestination; }};
}
