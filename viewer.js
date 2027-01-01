(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const hosted = location.hostname.endsWith('.github.io');
  const offline = location.protocol === 'file:' || hosted;
  const number = (n, decimals = 1) => n.toFixed(decimals);
  const count = n => n.toLocaleString('en-US') + (n === 1 ? ' attempt' : ' attempts');
  const failure = msg => {
    $('fault').textContent = msg;
    $('fault').hidden = false;
  };
  if (!window.RECORDING?.stages?.length) {
    failure('Recording unavailable. Check results/recording.js.');
    return;
  }
  if (!window.THREE || !window.ArmView || !window.armGeometry) {
    failure('Could not load the 3D scene. Check that all Motion Workshop files are present.');
    return;
  }
  const data = window.RECORDING;
  const panels = [];
  try {
    for (const info of data.methods) {
      const el = $('scene').content.firstElementChild.cloneNode(true);
      el.style.setProperty('--color', info.color);
      el.querySelector('h2 span').textContent = info.name;
      $('duo').append(el);
      const note = document.createElement('p');
      note.textContent = info.detail;
      $('details').append(note);
      panels.push({
        id: info.id, view: new ArmView(el.querySelector('.viewport')),
        distance: el.querySelector('.distance'), result: el.querySelector('.result'),
        success: el.querySelector('.success')
      });
    }
  } catch (e) {
    failure('Could not start the 3D view. Check that WebGL is available. ' + e.message);
    return;
  }
  const [left, right] = panels;
  left.view.onCamera = state => right.view.setCamera(state);
  right.view.onCamera = state => left.view.setCamera(state);
  $('resetView').onclick = () => left.view.reset();

  let stages, current, playing = false, time = 1000, clock = 0, raf;
  let liveStage = null, following = false, running = false, starting = false;
  let lastShown = null, lastIndex = -1, lastGoal = -1;
  const goalNo = () => Number($('goal').value);
  data.seeds.forEach((seed, i) => $('seed').add(new Option('#' + (i + 1), seed)));
  data.examples.forEach((p, i) => $('goal').add(new Option('#' + (i + 1), i)));
  $('tolerance').textContent = 'Tolerance ' + number(data.tolerance * 100, 1) + ' cm';
  function selectSeed(episodes) {
    stages = data.stages.filter(s => s.seed === Number($('seed').value))
      .sort((a,b) => a.episodes - b.episodes);
    $('stage').replaceChildren();
    for (const s of stages) $('stage').add(new Option(count(s.episodes), s.episodes));
    let idx = stages.findIndex(s => s.episodes === episodes);
    if (idx < 0) idx = stages.length - 1;
    $('stage').selectedIndex = idx;
    current = stages[idx];
  }
  function draw() {
    const k = goalNo(), target = data.examples[k];
    const idx = Math.round(Math.min(time, 1000) * (current.trials[left.id][k].q.length - 1) / 1000);
    if (lastShown === current && lastIndex === idx && lastGoal === k) return;
    if (lastGoal !== k) {
      $('coords').textContent = 'Target (cm)  ·  ' +
        target.map((value, i) => 'XYZ'[i] + ' ' + number(value * 100)).join('   /   ');
    }
    const final = current.trials[left.id][k].q.length - 1;
    const milliseconds = Math.round(idx / final * 1000);
    $('time').value = milliseconds;
    $('timeLabel').textContent = number(milliseconds / 1000, 2) + ' / 1.00 s';
    for (const p of panels) {
      const trial = current.trials[p.id][k];
      const {segments,tip} = window.armGeometry(trial.q[idx]);
      const distance = Math.hypot(...tip.map((v, i) => v - target[i]));
      p.view.show(segments, target, tip);
      p.distance.textContent = number(distance * 100) + ' cm';
      p.success.textContent = number(current.success[p.id] * 100) + '%';
      const done = idx === final, hit = distance <= data.tolerance;
      p.result.textContent = !done ? 'Moving' :
        (hit ? 'Hit' : 'Miss') + (trial.blocked ? ' · Contact' : '');
      p.result.className = 'result' + (done && trial.blocked ? ' stop' : done && hit ? ' hit' : '');
    }
    lastShown = current;
    lastGoal = k;
    lastIndex = idx;
  }
  function pause() {
    playing = false;
    cancelAnimationFrame(raf);
    $('playLabel').textContent = 'Play';
    $('play').setAttribute('aria-label', 'Play');
    $('playIcon').setAttribute('d', 'M3 1L15 8L3 15Z');
  }
  function applyLatest() {
    if (following && liveStage && liveStage !== current) follow(true);
  }
  function tick(stamp) {
    if (!playing) return;
    time += (stamp - clock) * Number($('speed').value);
    clock = stamp;
    if (time >= 1000 && $('mode').value === 'once') {
      time = 1000;
      pause();
    } else if (time >= 1350) {
      applyLatest();
      if ($('mode').value === 'all' && !following) {
        $('stage').selectedIndex = ($('stage').selectedIndex + 1) % stages.length;
        current = stages[$('stage').selectedIndex];
      }
      time = 0;
    }
    draw();
    if (playing) raf = requestAnimationFrame(tick);
  }
  function play() {
    if (playing) return;
    applyLatest();
    if (time >= 1000) time = 0;
    playing = true;
    clock = performance.now();
    $('playLabel').textContent = 'Pause';
    $('play').setAttribute('aria-label', 'Pause');
    $('playIcon').setAttribute('d', 'M3 1H7V15H3ZM10 1H14V15H10Z');
    raf = requestAnimationFrame(tick);
  }
  $('play').onclick = () => playing ? pause() : play();
  $('time').oninput = () => {
    pause();
    time = Number($('time').value);
    draw();
  };
  $('goal').onchange = draw;
  $('seed').onchange = () => {
    selectSeed(current.episodes);
    draw();
  };
  $('stage').onchange = () => {
    current = stages[$('stage').selectedIndex];
    draw();
  };
  selectSeed();
  draw();

  async function api(path, body) {
    const response = await fetch('/api/' + path, body === undefined ? {cache:'no-store'} : {
      method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)
    });
    if (!response.ok) {
      let message;
      try { message = (await response.json()).error; } catch {}
      throw new Error(message || 'HTTP ' + response.status);
    }
    return response.json();
  }

  function notice(message, error = false) {
    $('statusBox').hidden = !message;
    $('statusBox').classList.toggle('error', error);
    $('status').textContent = message;
  }
  function follow(active) {
    following = active;
    $('sampleNote').textContent = (active ? 'Live training' : 'Recording') + ' · Index fingertip';
    $('seed').disabled = $('stage').disabled = active;
    $('follow').setAttribute('aria-pressed', String(active));
    $('follow').textContent = active ? 'View recording' : 'Follow training';
    if (active && liveStage) {
      $('seed').value = liveStage.seed;
      selectSeed(liveStage.episodes);
      current = liveStage;
      if (Number($('stage').value) !== current.episodes) {
        $('stage').add(new Option(count(current.episodes), current.episodes));
        $('stage').value = current.episodes;
      }
    } else if (!active) {
      selectSeed(current.episodes);
    }
    draw();
  }
  $('follow').onclick = () => {
    follow(!following);
    if (following) play();
  };
  let timer, pollId = 0, pendingReload = false;
  async function poll() {
    const id = ++pollId;
    clearTimeout(timer);
    try {
      const info = await api('live');
      if (id !== pollId) return;
      const previous = running;
      running = info.running;
      $('train').disabled = running || starting;
      $('train').textContent = running ? 'Training in progress' : 'Train on GPU';
      $('progress').hidden = !running;
      $('progress').value = info.progress;
      $('follow').hidden = !running;
      if (running) {
        const s = info.stage;
        if (!previous) following = true;
        const changed = s && (s.seed !== liveStage?.seed || s.episodes !== liveStage?.episodes);
        const firstLive = !liveStage && changed;
        if (changed) liveStage = s;
        // Keep both models on one snapshot through the end of each replay.
        if (!previous || (following && (firstLive || (changed && !playing)))) {
          follow(following);
          if (following && firstLive && !$('compare').hidden) {
            time = 0;
            play();
          }
        }
        notice(number(info.progress * 100, 0) + '% · ' + (info.message || 'Training in progress'));
      } else {
        if (following) follow(false);
        liveStage = null;
        if (info.error) notice(info.error, true);
        else if (previous) {
          if ($('compare').hidden) pendingReload = true;
          else location.reload();
          return;
        } else notice(info.message || '');
      }
    } catch (error) {
      if (id !== pollId) return;
      $('train').disabled = true;
      notice('Could not reach the local server. ' + error.message, true);
    }
    if (id === pollId) timer = setTimeout(poll, running ? 600 : 2500);
  }
  $('train').onclick = async () => {
    if (running || starting) return;
    clearTimeout(timer);
    ++pollId;
    starting = true;
    $('train').disabled = true;
    notice('Starting GPU training…');
    try {
      await api('train', {});
      starting = false;
      poll();
    } catch (e) {
      starting = false;
      $('train').disabled = false;
      notice('Could not start training. ' + e.message, true);
      timer = setTimeout(poll, 3500);
    }
  };
  if (offline) notice(hosted
    ? 'Interactive replay. Download the project and run Start.cmd for manual control and GPU training.'
    : 'Viewing a saved recording. Run Start.cmd to enable GPU training and manual control.');
  else poll();

  let hand, accepted = [...data.home], requested = [...accepted];
  let busy = false, pending = false, generation = 0;
  const knobs = [];
  const names = ['Base','Shoulder','Elbow','Third link','Wrist rotation',
    'Thumb','Index finger','Middle finger','Ring finger','Little finger','Finger adduction'];
  function syncKnobs(q) {
    knobs.forEach(({input,output,unit}, i) => {
      input.value = q[i];
      output.textContent = number(q[i]) + unit;
    });
  }
  function pose(message, warning = false) {
    hand.show(window.armGeometry(accepted).segments);
    $('handStatus').textContent = message;
    $('handStatus').classList.toggle('warn', warning);
  }
  async function move() {
    if (busy || !pending) return;
    busy = true;
    pending = false;
    const sent = generation;
    try {
      const result = await api('move', {initial:accepted, goal:requested});
      if (sent !== generation) return;
      accepted = result.end;
      pose(result.blocked ? 'Contact detected. The arm stopped at the last valid pose.' :
        'Pose applied.', result.blocked);
    } catch (error) {
      if (sent === generation) {
        pending = false;
        pose('Could not apply the pose. ' + error.message, true);
      }
    } finally {
      busy = false;
      if (pending) move();
      else {
        requested = [...accepted];
        syncKnobs(accepted);
      }
    }
  }
  names.forEach((name, i) => {
    const label = document.createElement('label');
    const input = document.createElement('input'), output = document.createElement('output');
    const unit = i >= 5 && i <= 9 ? '%' : '°';
    Object.assign(input,{type:'range',min:data.ranges[i][0],max:data.ranges[i][1],
      step:0.1,id:'joint' + i,disabled:offline});
    input.setAttribute('aria-label', name);
    output.setAttribute('for', input.id);
    input.oninput = () => {
      requested[i] = Number(input.value);
      output.textContent = number(requested[i]) + unit;
      pending = true;
      move();
    };
    knobs.push({input,output,unit});
    label.append(name,output,input);
    $('sliders').append(label);
  });
  syncKnobs(accepted);
  $('resetHand').disabled = offline;
  $('manualOffline').hidden = !offline;
  $('resetHand').onclick = () => {
    ++generation;
    pending = false;
    accepted = [...data.home];
    requested = [...accepted];
    syncKnobs(accepted);
    pose('Home pose.');
  };
  $('resetHandView').onclick = () => hand.reset();
  function switchTab(manual) {
    if (manual) pause();
    if (!manual && pendingReload) { location.reload(); return; }
    $('compare').hidden = manual;
    $('manual').hidden = !manual;
    $('compareTab').setAttribute('aria-pressed', String(!manual));
    $('manualTab').setAttribute('aria-pressed', String(manual));
    if (manual && !hand) {
      hand = new ArmView($('handView'));
      pose('Home pose.');
    }
  }
  $('compareTab').onclick = () => switchTab(false);
  $('manualTab').onclick = () => switchTab(true);
})();
