'use strict';

function initTheme(draw) {
  const picker = document.getElementById('skin');
  const systemDark = matchMedia('(prefers-color-scheme: dark)');
  const skinKey = 'audivane-lab-skin';
  function applySkin(preference) {
    const skin = ['system','light','dark'].includes(preference) ? preference : 'dark';
    picker.value = skin;
    document.documentElement.dataset.skin = skin === 'system' ? (systemDark.matches ? 'dark' : 'light') : skin;
    draw();
  }
  picker.onchange = () => {
    applySkin(picker.value);
    try { localStorage.setItem(skinKey, picker.value); } catch { /* Private browsing */ }
  };
  systemDark.addEventListener('change', () => applySkin(picker.value));
  window.addEventListener('storage', e => { if (e.key === skinKey) applySkin(e.newValue); });
  let preference;
  try { preference = localStorage.getItem(skinKey); } catch { /* Use the default */ }
  applySkin(preference);
  document.fonts.ready.then(draw);
}
