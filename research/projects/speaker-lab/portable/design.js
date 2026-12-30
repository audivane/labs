'use strict';

const byId = id => document.getElementById(id);
const plots = createCharts();
initTheme(plots.draw);
const fields = [
  ['Volume', 'L', 4, 150, 1],
  ['Tuning', 'Hz', 10, 120, .1],
  ['Resonance', 'Hz', 10, 150, 1],
  ['Compliance', 'L', 3, 150, 1],
  ['Electrical Q', '', .2, 1.5, .01],
  ['Mechanical Q', '', 1, 12, .1],
  ['DC resistance', 'Ω', 2, 16, .1],
  ['Inductance', 'mH', .05, 3, .01],
  ['Cone area', 'cm²', 35, 500, 1],
];
const presets = {
  deep: [130, 16, 16, 105, .45, 5, 4, 1.2, 450],
  monitor: [20, 36, 55, 35, .35, 2.8, 6.4, .7, 133],
};
let core, model, preset = 'deep', vented = true;
const controls = fields.map(([name, unit, min, max, step], i) => {
  if (i === 2) {
    const heading = document.createElement('h3');
    heading.textContent = 'Driver';
    byId('parameters').append(heading);
  }
  const row = document.createElement('div');
  row.className = 'control';
  row.innerHTML = '<label for="n'+i+'">'+name+'</label><input type="range"><input id="n'+i+'" type="number"><span>'+unit+'</span>';
  const inputs = [...row.querySelectorAll('input')];
  for (const input of inputs) {
    Object.assign(input, {min, max, step});
    input.setAttribute('aria-label', name+' '+unit);
    input.oninput = () => {
      if (input.value && input.validity.valid) inputs[input === inputs[0] ? 1 : 0].value = input.value;
      byId('preset').value = 'custom';
      update();
    };
  }
  byId('parameters').append(row);
  if (i === 1) byId('parameters').append(tuningSteps(inputs[1]));
  return inputs;
});

function update() {
  if (!core) return;
  document.querySelectorAll('#box button').forEach((b,i) => b.setAttribute('aria-pressed', i === +vented));
  controls[1][0].parentElement.classList.toggle('off', !vented);
  if (!vented) controls[1][1].value = controls[1][0].value;
  for (const input of controls[1]) input.disabled = !vented;
  const bad = controls.find(([, n]) => !n.disabled && (!n.value || !n.validity.valid));
  const values = controls.map(([slider, n]) => n.disabled ? slider.valueAsNumber : n.valueAsNumber);
  model = null;
  if (!bad && core.compute(+vented,...values) === 1) {
    const samples = key => Array.from(new Float64Array(core.memory.buffer, core[key](), core.length()));
    model = {hz:samples('hz'), db:samples('db'), ohm:samples('ohm'), f3_hz:core.f3()};
  }
  byId('export').disabled = !model;
  byId('problem').hidden = !!model;
  byId('problem').textContent = model ? '' : 'Check the highlighted driver or enclosure value.';
  plots.show(model);
}
function loadPreset() {
  byId('preset').value = preset;
  vented = true;
  controls.forEach((inputs,i) => inputs.forEach(input => input.value = presets[preset][i]));
  update();
}
byId('preset').onchange = e => { preset = e.target.value; loadPreset(); };
byId('reset').onclick = loadPreset;
plots.setBass(true);
document.querySelectorAll('#box button').forEach((button,i) => {
  button.onclick = () => { vented = !!i; byId('preset').value = 'custom'; update(); };
});
let csvUrl;
window.addEventListener('pagehide', () => URL.revokeObjectURL(csvUrl));
byId('export').onclick = () => {
  if (!model) return;
  const rows = model.hz.map((f,i) => [f,model.db[i],model.ohm[i]].map(x=>x.toFixed(6)).join(','));
  const file = new Blob(['frequency_hz,relative_db,impedance_ohm\n'+rows.join('\n')+'\n'], {type:'text/csv'});
  const link = document.createElement('a');
  URL.revokeObjectURL(csvUrl);
  csvUrl = URL.createObjectURL(file);
  link.href = csvUrl;
  link.download = 'speaker-response.csv';
  link.click();
};
loadPreset();
WebAssembly.instantiate(Uint8Array.from(atob('WASM_BASE64'), c => c.charCodeAt(0))).then(({instance}) => {
  if (instance.exports.version() !== 1) throw Error('Version mismatch');
  core = instance.exports;
  update();
}).catch(() => {
  byId('problem').hidden = false;
  byId('problem').textContent = 'This browser could not load the offline model. Enable WebAssembly and reopen the designer.';
});
