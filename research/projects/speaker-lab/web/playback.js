'use strict';

// The offline graph parity checks supply their own context and tier.
let context, impulse, playing, guard, fading, pendingMix;
let liveTier = 'linear';

function createPlayback(state, { $, rate, toggle, report, controls, cancelPair, clearRender }) {
  let monitor, source, drive, moduleReady, retireTimer;
  let selected = 'preview', fileVersion = 0;
  let offset = 0, started = 0, frame, playVersion = 0;
  function audio() {
    if (!context) {
      context = new AudioContext({sampleRate:rate});
      monitor = context.createGain();
      monitor.gain.value = 10**($('volume').value/20);
      monitor.connect(context.destination);
    }
    return context;
  }
  $('volume').oninput = e => {
    const db = e.target.valueAsNumber;
    $('gain').textContent = db+' dB';
    if (monitor) monitor.gain.setTargetAtTime(10**(db/20),context.currentTime,.015);
  };
  function updateDrive() {
    if (impulse && state.model && !pendingMix)
      impulse.entry.gain.setTargetAtTime(impulse.volts*10**(state.config.drive_db/20),context.currentTime,.015);
  }
  function worklet(name, processorOptions) {
    return new AudioWorkletNode(context, name, {
      channelCount:2, channelCountMode:'explicit', outputChannelCount:[2], processorOptions
    });
  }
  function stopFault(error) {
    pause(true);
    if (guard) {
      guard.onprocessorerror = guard.port.onmessage = null;
      guard.port.postMessage({dispose:true});
      guard.port.close();
      guard.disconnect();
      guard = null;
    }
    report('play', Error(error));
  }
  async function preparePreview() {
    if (!context.audioWorklet || context.sampleRate !== rate)
      throw Error('Live preview requires a 48 kHz AudioWorklet context. Use a rendered clip instead.');
    moduleReady ??= context.audioWorklet.addModule('/driver.js');
    try { await moduleReady; } catch(e) { moduleReady = null; throw e; }
    if (!guard) {
      guard = worklet('output-guard', {});
      guard.connect(monitor);
      guard.onprocessorerror = () => stopFault('Preview guard stopped.');
      guard.port.onmessage = ({data}) => { if (data.error) return stopFault(data.error); $('liveStatus').textContent = 'Output limited · lower drive'; };
    }
  }
  function kernel(channels) {
    const taps = channels.map(text => {
      const raw = atob(text);
      const bytes = new Uint8Array(raw.length);
      for(let i=0;i<raw.length;i++) bytes[i] = raw.charCodeAt(i);
      return new Float32Array(bytes.buffer);
    });
    const ir = context.createBuffer(taps.length,Math.max(...taps.map(ch=>ch.length)),rate);
    taps.forEach((ch,i)=>ir.copyToChannel(ch,i));
    const convolver = context.createConvolver();
    convolver.normalize = false;
    convolver.buffer = ir;
    return convolver;
  }
  function buildGraph() {
    const entry = context.createGain();
    const mix = context.createGain();
    const nodes = [entry,mix];
    const convolve = channels => {
      const node = kernel(channels);
      nodes.push(node);
      return node;
    };
    if (liveTier === 'linear') {
      entry.connect(convolve(state.model.ir)).connect(mix);
    } else {
      // Drive is upstream. Return the pressure signals to the preview reference after summation.
      entry.gain.value = 5;
      const solver = worklet(liveTier+'-driver',state.model.solver);
      nodes.push(solver);
      solver.onprocessorerror = () => stopFault('Driver solver stopped.');
      solver.port.onmessage = event => { if(event.data.error) stopFault(event.data.error); };
      const sum = context.createGain();
      sum.gain.value = .2/state.model.preview_scale;
      nodes.push(sum);
      const lf = state.model.low.length ? entry.connect(convolve(state.model.low)) : entry;
      lf.connect(solver);
      const post = convolve(state.model.post);
      if (state.model.post.length === 4) {
        solver.connect(sum);
        if (state.model.high.length) entry.connect(convolve(state.model.high)).connect(sum);
        sum.connect(post).connect(mix);
      } else {
        solver.connect(post).connect(sum);
        if (state.model.high.length) entry.connect(convolve(state.model.high)).connect(sum);
        sum.connect(mix);
      }
    }
    return {entry,mix,upstream:drive,nodes,volts:entry.gain.value};
  }
  function connectImpulse() {
    if (fading) { pendingMix = true; return; }
    pendingMix = false;
    const next = buildGraph();
    guard.port.postMessage({rearm:true});
    $('liveStatus').textContent = 'Ideal amp · '+liveTier+' preview';
    next.entry.gain.value = next.volts*10**(state.config.drive_db/20);
    const now = context.currentTime;
    next.mix.gain.setValueAtTime(0,now);
    next.mix.gain.linearRampToValueAtTime(1,now+.045);
    next.upstream.connect(next.entry);
    next.mix.connect(guard);
    fading = impulse;
    impulse = next;
    if (!fading) return;
    fading.mix.gain.cancelScheduledValues(now);
    fading.mix.gain.setValueAtTime(fading.mix.gain.value,now);
    fading.mix.gain.linearRampToValueAtTime(0,now+.045);
    function retire() {
      if(context.currentTime < now+.045) { retireTimer = setTimeout(retire,16); return; }
      disconnect(fading);
      fading = null;
      if (pendingMix && playing==='preview' && state.model) {
        try { connectImpulse(); } catch(e) { stopFault(e.message); }
      }
    }
    retireTimer = setTimeout(retire,55);
  }
  function disconnect(path) {
    path.upstream.disconnect(path.entry);
    for(const node of path.nodes) {
      node.disconnect();
      if(node.port) {
        node.onprocessorerror = node.port.onmessage = null;
        node.port.postMessage({dispose:true});
        node.port.close();
      }
    }
  }
  const liveChoices = ['Linear','Behavioral','Physical'];
  toggle($('liveTier'), liveChoices, 0, index => {
    const tier = liveChoices[index].toLowerCase();
    if (tier === liveTier) return;
    liveTier = tier;
    $('liveStatus').textContent = 'Ideal amp · '+tier+' preview';
    if (playing==='preview' && state.model) {
      try { connectImpulse(); } catch(e) { stopFault(e.message); }
    }
  });
  function buffer() { return selected === 'preview' ? state.clip : state.rendered?.buffer; }
  function position() { return playing ? Math.max(0,context.currentTime-started) : offset; }
  function clock(seconds) {
    return Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');
  }
  function time() {
    const length = buffer()?.duration || 0;
    const now = Math.min(position(),length);
    $('seek').max = length || 1;
    $('seek').value = now;
    $('clock').textContent = clock(now)+' / '+clock(length);
  }
  function tick() {
    time();
    frame = requestAnimationFrame(tick);
  }
  function pause(reset = false) {
    playVersion++;
    offset = reset ? 0 : position();
    playing = null;
    cancelAnimationFrame(frame);
    if (source) {
      source.onended = null;
      source.stop();
      source.disconnect();
      source = null;
    }
    clearTimeout(retireTimer);
    pendingMix = false;
    if (fading) disconnect(fading);
    fading = null;
    if (impulse) disconnect(impulse);
    impulse = drive = null;
    controls();
  }
  async function play(mode) {
    if (mode === playing) return pause();
    pause(selected !== mode);
    selected = mode;
    const version = playVersion;
    report('play');
    try {
      await audio().resume();
      if (mode === 'preview') await preparePreview();
      if (version !== playVersion || !buffer() || (mode === 'preview' && !state.model)) return;
      source = context.createBufferSource();
      source.buffer = buffer();
      if (mode === 'preview') {
        drive = context.createGain();
        drive.gain.value = 1;
        drive.channelCount = 2;
        drive.channelCountMode = 'explicit';
        source.connect(drive);
        connectImpulse();
      } else source.connect(monitor);
      if (offset >= buffer().duration) offset = 0;
      source.onended = () => { if (version === playVersion) pause(true); };
      started = context.currentTime-offset;
      source.start(0,offset);
      playing = mode;
      controls();
      tick();
    } catch(e) {
      if (version === playVersion) {
        if (source) source.disconnect();
        source = null;
        pause();
        report('play',e);
      }
    }
  }
  $('preview').onclick = () => play('preview');
  $('playRender').onclick = () => play('render');
  $('seek').oninput = e => {
    const resume = playing;
    const next = e.target.valueAsNumber;
    pause();
    offset = next;
    if (resume) play(resume);
    else time();
  };
  $('open').onclick = () => $('file').click();
  $('file').onchange = async e => {
    const file = e.target.files[0];
    if (!file) return;
    e.target.value = '';
    const version = ++fileVersion;
    cancelPair();
    pause(true);
    state.clip = null;
    clearRender();
    report('file');
    report('play');
    $('filename').textContent = 'Decoding…';
    try {
      const decoded = await audio().decodeAudioData(await file.arrayBuffer());
      if (version !== fileVersion) return;
      if (decoded.numberOfChannels > 2) throw Error('Choose a mono or stereo audio file.');
      for(let ch=0; ch<decoded.numberOfChannels; ch++) {
        const data = decoded.getChannelData(ch);
        for(let i=0; i<data.length; i++) {
          if(!(Math.abs(data[i])<=1.000001))
            throw Error('Decoded audio exceeds full scale or contains invalid samples. Reduce the source level.');
        }
      }
      state.clip = decoded;
      $('filename').textContent = file.name;
      $('filename').title = file.name;
    } catch (err) {
      if (version !== fileVersion) return;
      $('filename').textContent = 'Choose a local audio file';
      report('file',err);
    }
    controls();
  };

  function resetRender() {
    if (selected === 'render') {
      pause(true);
      selected = 'preview';
    }
  }
  function transportControls() {
    $('preview').disabled = state.changingDestination || playing !== 'preview' && !(state.clip && state.model);
    $('preview').textContent = playing === 'preview' ? 'Pause preview' : 'Play preview';
    $('playRender').disabled = $('wav').disabled = !state.rendered;
    $('playRender').textContent = playing === 'render' ? 'Pause render' : 'Play render';
    $('seek').disabled = !buffer();
    time();
  }

  return {audio, updateDrive, buildGraph, connectImpulse, stopFault, pause, resetRender, transportControls};
}
