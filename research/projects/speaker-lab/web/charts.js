'use strict';

// The graphs display the virtual small-signal model, regardless of playback tier.
function createCharts() {
  const $ = id => document.getElementById(id);
  let model, original, secondary = 'ohm', cursor = null, bass = false;
  function setBass(active) {
    bass = active;
    for (const b of $('band').children) b.setAttribute('aria-pressed', b.dataset.band === (bass ? 'bass' : 'full'));
    document.body.classList.toggle('bass-focus', bass);
    show(original);
  }
  function show(next) {
    original = next;
    model = next;
    if (next && bass) {
      const end = next.hz.findIndex(hz => hz > 500);
      const trim = data => end < 0 ? data : data?.slice(0,end+1);
      model = {hz:trim(next.hz), db:trim(next.db), ohm:trim(next.ohm),
        spread:trim(next.spread), f3_hz:next.f3_hz};
    }
    $('f3').textContent = !model ? '' : Number.isFinite(model.f3_hz)
      ? 'Bass F3 · '+model.f3_hz.toFixed(1)+' Hz' : 'Bass F3 outside plot';
    cursor = null;
    draw();
  }
  for (const b of $('band').children) b.onclick = () => setBass(b.dataset.band === 'bass');
  function frequency(hz) {
    return hz >= 1000 ? +(hz/1000).toFixed(2)+'k' : String(+hz.toFixed(1));
  }
  const left = 43, right = 15;
  function plot(id,key,color,token) {
    const canvas = $(id);
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    const ctx = canvas.getContext('2d');
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(h*dpr)) {
      canvas.width = Math.round(w*dpr);
      canvas.height = Math.round(h*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,h);
    if (!model || w <= left+right) return;
    const values = model[key], hz = model.hz;
    const first = Math.log10(hz[0]), last = Math.log10(hz.at(-1));
    const x = f => left + (Math.log10(f)-first)/(last-first)*(w-left-right);
    let low = Infinity, high = -Infinity;
    for (const v of values) { low = Math.min(low,v); high = Math.max(high,v); }
    const approx = Math.max(high-low,1)/Math.max(2,Math.floor(h/40));
    const scale = 10**Math.floor(Math.log10(approx));
    const step = [1,2,2.5,5,10].find(n => n*scale >= approx)*scale;
    low = Math.floor(low/step)*step;
    high = Math.max(low+step,Math.ceil(high/step)*step);
    const y = v => 10+(high-v)/(high-low)*(h-33);
    function grid(x1,y1,x2,y2,bright) {
      ctx.strokeStyle = token(bright ? '--grid-strong' : '--grid');
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.lineWidth = 1;
    ctx.fillStyle = token('--muted');
    ctx.font = '11px ' + token('--mono');
    ctx.textAlign = 'right';
    for (let i=0; i <= Math.round((high-low)/step); i++) {
      const value = low+step*i;
      grid(left,y(value),w-right,y(value),true);
      ctx.fillText(+value.toFixed(3),left-7,y(value)+4);
    }
    ctx.textAlign = 'center';
    let previous = -Infinity;
    for (let d=Math.floor(first); d<=last; d++) {
      for (let n=1;n<=9;n++) {
        const f = n*10**d;
        if (f<hz[0] || f>hz.at(-1)) continue;
        const px = x(f);
        const major = n === 1 || n === 2 || n === 5;
        grid(px,10,px,h-23,major);
        if (major && px-previous>38) {
          ctx.fillText(frequency(f),px,h-6);
          previous = px;
        }
      }
    }
    ctx.beginPath();
    values.forEach((v,i) => ctx.lineTo(x(hz[i]),y(v)));
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.8;
    ctx.stroke();
    if (key === 'db' && Number.isFinite(model.f3_hz)) {
      const peak = Math.max(...values.filter((_, i) => hz[i] <= 200));
      ctx.fillStyle = token('--fg');
      ctx.beginPath();
      ctx.arc(x(model.f3_hz),y(peak-3),3,0,2*Math.PI);
      ctx.fill();
    }
    if (cursor !== null) {
      const px = x(hz[cursor]);
      ctx.lineWidth = 1;
      ctx.strokeStyle = token('--fg');
      ctx.beginPath(); ctx.moveTo(px,10); ctx.lineTo(px,h-23); ctx.stroke();
      ctx.fillStyle = color;
      ctx.beginPath(); ctx.arc(px,y(values[cursor]),4,0,2*Math.PI); ctx.fill();
    }
  }
  function draw() {
    const style = getComputedStyle(document.documentElement);
    const token = name => style.getPropertyValue(name).trim();
    plot('response','db',token('--ch-l'),token);
    plot('detail',secondary,token('--ch-r'),token);
    const i = cursor;
    $('level').textContent = model && i !== null ? frequency(model.hz[i])+' Hz · '+model.db[i].toFixed(2)+' dB' : '';
    $('measurement').textContent = model && i !== null ? model[secondary][i].toFixed(2)+(secondary==='ohm'?' Ω':' dB') : '';
  }
  for (const canvas of document.querySelectorAll('canvas')) {
    new ResizeObserver(draw).observe(canvas);
    canvas.onpointermove = canvas.onpointerdown = e => {
      if (!model) return;
      const hz = model.hz;
      const frac = (e.offsetX-left)/(canvas.clientWidth-left-right);
      const freq = hz[0]*(hz.at(-1)/hz[0])**frac;
      let i = 0;
      while (i+1<hz.length && freq>Math.sqrt(hz[i]*hz[i+1])) i++;
      cursor = i;
      draw();
    };
    canvas.onpointerleave = () => {cursor = null; draw();};
  }
  $('secondary').onclick = e => {
    if (!e.target.dataset.key) return;
    secondary = e.target.dataset.key;
    for (const el of $('secondary').children) el.setAttribute('aria-pressed',el === e.target);
    draw();
  };

  return {show, draw, setBass};
}

// Nudge the existing numeric input so both graphs and the render use the same value.
function tuningSteps(number) {
  const row = document.createElement('div');
  row.className = 'tuning-steps';
  for (const step of [-1,-.1,.1,1]) {
    const button = document.createElement('button');
    button.textContent = (step > 0 ? '+' : '−') + Math.abs(step) + ' Hz';
    button.onclick = () => {
      if (number.disabled || !Number.isFinite(number.valueAsNumber)) return;
      number.value = Math.min(+number.max,Math.max(+number.min,number.valueAsNumber + step)).toFixed(1);
      number.dispatchEvent(new Event('input'));
      number.dispatchEvent(new Event('change'));
    };
    row.append(button);
  }
  return row;
}
