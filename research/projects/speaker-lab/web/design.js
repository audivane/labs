'use strict';

function createDesign(state, { $, button, toggle, charts, request, report, schedule, updateDrive,
    pairControl, cancelPair, clearRender, destinationStatus, refreshLibrary,
    choiceValues, renderChoices, updateCompute, updateCouplingControl }) {
  const groups = {
    Driver: {
      'Enclosure': [
        ['volume_l','Volume','L'], ['tuning_hz','Tuning','Hz'], ['crossover_hz','Crossover','Hz'],
      ],
      'Driver parameters': [
        ['fs_hz','Resonance','Hz'], ['vas_l','Compliance Vₐₛ','L'], ['qes','Electrical Q',''],
        ['qms','Mechanical Q',''], ['re_ohm','DC resistance','Ω'], ['le_mh','Inductance','mH'],
        ['sd_cm2','Cone area','cm²'],
      ],
    },
    Room: {
      Dimensions: [['width_m','Width','m'],['length_m','Length','m'],['height_m','Height','m']],
      Placement: [['distance_m','Distance','m'],['spacing_m','Spacing','m'],['toe_deg','Toe-in','°'],['radius_m','Seat radius','m']],
      Acoustics: [['absorption','Absorption',''],['decay_s','Decay','s'],['wet','Room mix','']],
    },
    Behavior: {
      'Model scales': [['motor','Motor','×'],['suspension','Suspension','×'],['inductance','Inductance','×'],
        ['port_loss','Port loss','×'],['heat','Heating','×']],
    },
  };
  // Synthetic driver and room designs.
  const examples = {
    near: {vented:false, volume_l:10, distance_m:1, spacing_m:1.1, toe_deg:29, wet:.15, decay_s:.2},
    room: {volume_l:34, tuning_hz:32, spacing_m:2.4, distance_m:3, wet:.55, decay_s:.48},
    deep: {vented:true, volume_l:130, tuning_hz:16, fs_hz:16, vas_l:105, qes:.45, qms:5,
      re_ohm:4, le_mh:1.2, sd_cm2:450, crossover_hz:0, wet:0, radius_m:0},
    dry: {wet:0, radius_m:0},
  };
  let tab = 'Driver';
  function field([key, name, unit]) {
    const row = document.createElement('div');
    row.className = 'control';
    row.innerHTML = '<label></label><input type="range"><input type="number"><span></span>';
    const [label, range, number, suffix] = row.children;
    label.textContent = name;
    number.id = key;
    label.htmlFor = key;
    suffix.textContent = unit;
    const [min,max,step] = state.defaults.limits[key];
    for (const el of [range,number]) {
      Object.assign(el, {min,max,step,value:state.config[key]});
      el.setAttribute('aria-label', name + ' ' + unit);
    }
    number.value = range.value;
    range.oninput = () => {
      number.value = range.value;
      edit(key, range.valueAsNumber);
    };
    number.onchange = () => {
      if (Number.isFinite(number.valueAsNumber)) {
        range.value = number.value;
        edit(key,range.valueAsNumber);
      }
      number.value = range.value;
    };
    number.onkeydown = e => { if (e.key === 'Enter') number.blur(); };
    return row;
  }
  function enablePort() {
    for (const key of ['tuning_hz','port_loss']) {
      const row = $(key)?.parentElement;
      if (!row) continue;
      row.classList.toggle('off', !state.config.vented);
      row.querySelectorAll('input').forEach(el => el.disabled = !state.config.vented);
    }
  }
  function parameters() {
    const panel = $('parameters');
    panel.replaceChildren();
    for (const [title,items] of Object.entries(groups[tab])) {
      const heading = document.createElement('h3');
      heading.textContent = title;
      panel.append(heading);
      if (title === 'Enclosure') {
        const box = document.createElement('div');
        box.id = 'box';
        box.className = 'switch';
        toggle(box, ['Sealed','Vented'], Number(state.config.vented), i => {
          edit('vented', Boolean(i));
          enablePort();
        });
        panel.append(box);
      }
      for (const item of items) {
        panel.append(field(item));
        if (item[0] === 'tuning_hz') panel.append(tuningSteps($('tuning_hz')));
      }
      if (title === 'Enclosure') {
        const hint = document.createElement('p');
        hint.textContent = '0 Hz bypasses the crossover. Roomcal targets start at 20 Hz.';
        panel.append(hint);
      }
    }
    enablePort();
  }
  function slots() {
    for (const id of ['A','B']) {
      const same = JSON.stringify(state.memories[id]) === JSON.stringify(state.config);
      $('recall'+id).disabled = !state.memories[id];
      $('recall'+id).setAttribute('aria-pressed', same);
      $('store'+id).textContent = same ? 'Stored' : 'Store';
      $('store'+id).disabled = same;
    }
    pairControl();
  }
  function loadFitDesign() {
    apply({...state.defaults.fit_config, coupling:'fitted'});
  }
  function edit(key,value) {
    if (state.config[key] === value) return;
    const priorTweeter = state.config.tweeter;
    // A shared supply or physical tweeter cannot ride on a fitted render:
    // demote to the coupled solver first instead of silently reverting the choice.
    if ((key === 'supply' && value === 'shared') || (key === 'tweeter' && value === 'physical'))
      if (state.config.coupling === 'fitted') state.config.coupling = 'coupled';
    state.config[key] = value;
    updateCouplingControl();
    slots();
    clearRender();
    if (key === 'drive_db') updateDrive();
    else if (key === 'amp') $('transformer').hidden = !['set','set_tube'].includes(state.config.amp);
    // The crossover preview follows the cold impedance of the selected tweeter.
    if (priorTweeter !== state.config.tweeter || !['drive_db','amp','tier','coupling','primary_h','supply','field'].includes(key)) schedule();
  }
  function apply(values) {
    state.config = {...values};
    for (const key of ['supply','tweeter','field'])
      if (!choiceValues(key).includes(state.config[key])) state.config[key] = choiceValues(key)[0];
    for (const key of ['amp','tier','supply','tweeter','field']) $(key).value = state.config[key];
    updateCouplingControl();
    parameters();
    $('transformer').hidden = !['set','set_tube'].includes(state.config.amp);
    $('transformer').replaceChildren(field(['primary_h','Primary inductance','H']));
    $('drive').replaceChildren(field(['drive_db','Input drive','dB']));
    slots();
    // Keep the previous graph at its original drive until the recall succeeds.
    state.model = null;
    clearRender();
    schedule(0);
  }
  async function init() {
    report('defaults');
    try {
      state.defaults = await (await request('/defaults')).json();
      $('portable').hidden = !state.defaults.portable;
      destinationStatus();
      const names = {ideal:'Ideal', set:'SET · regulated',set_tube:'SET · tube rectifier',ss:'Solid state',pp:'Push-pull',
        linear:'Linear',behavioral:'Behavioral',physical:'Physical'};
      for (const key of ['amp','tier']) {
        const select = $(key);
        select.replaceChildren(...state.defaults.choices[key].map(value => new Option(names[value] || value, value)));
        if (key === 'amp' && state.defaults.nam) select.replaceChildren(new Option('NAM device','ideal'));
        select.disabled = key === 'amp' && state.defaults.nam;
        select.onchange = () => edit(key,select.value);
      }
      const couplingSelect = $('coupling');
      couplingSelect.replaceChildren(
        new Option('Fixed load','fixed'),
        new Option('Coupled solver','coupled'),
        ...(state.defaults.fit_config ? [new Option('Fitted (experimental)','fitted')] : [])
      );
      couplingSelect.disabled = false;
      couplingSelect.onchange = () => edit('coupling', couplingSelect.value);
      for (const key of ['supply','tweeter','field']) {
        const select = $(key);
        const names = Object.fromEntries(renderChoices[key]);
        select.replaceChildren(...choiceValues(key).map(value => new Option(names[value] || value, value)));
        select.onchange = () => edit(key, select.value);
      }
      $('fitMode').onchange = e => { state.fitMode = e.target.value; updateCompute(); };
      $('fieldBackend').onchange = () => { cancelPair(); clearRender(); };
      $('fitDesign').onclick = loadFitDesign;
      $('slots').replaceChildren();
      for (const id of ['A','B']) {
        const holder = document.createElement('div');
        holder.className = 'slot';
        const recall = button('Recall '+id, () => apply(state.memories[id]));
        recall.id = 'recall'+id;
        const store = button('Store', () => { cancelPair(); state.memories[id] = {...state.config}; slots(); });
        store.id = 'store'+id;
        store.setAttribute('aria-label', 'Store current design in '+id);
        holder.append(recall,store);
        $('slots').append(holder);
      }
      $('examples').disabled = false;
      $('examples').onchange = e => {
        if (!e.target.value) return;
        const deep = e.target.value === 'deep';
        if (deep) $('tabs').firstElementChild.click();
        charts.setBass(deep);
        apply({...state.defaults.config, ...examples[e.target.value]});
        e.target.value = '';
      };
      $('reset').disabled = false;
      $('reset').onclick = () => {
        charts.setBass(false);
        state.fitMode = 'standard';
        $('fitWorkers').value = '1';
        $('fieldBackend').value = 'cpu';
        apply(state.defaults.config);
      };
      const tabs = Object.keys(groups);
      toggle($('tabs'),tabs,0,i => {tab=tabs[i]; parameters();});
      apply(state.defaults.config);
      refreshLibrary();
    } catch (e) {
      $('status').textContent = 'Offline';
      report('defaults',e,init);
    }
  }

  return {init, edit, apply, slots};
}
