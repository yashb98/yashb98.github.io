// Timings are integer microseconds, so the deadline comparison is inclusive
// without rounding a response down into an earlier millisecond.
(() => {
  const panel = document.querySelector('#budget');
  const runs = window.gb10Runs;
  if (!panel || !runs) return;
  const slider = panel.querySelector('#deadline-ms');
  const readout = panel.querySelector('#deadline-time');
  const note = panel.querySelector('.deadline-takeaway');
  const rows = panel.querySelectorAll('tr[data-run]');
  const presets = panel.querySelectorAll('button[data-ms]');

  function update() {
    const ms = Number(slider.value);
    const seconds = (ms / 1000).toFixed(2);
    readout.textContent = seconds + ' s';
    slider.setAttribute('aria-valuetext', seconds + ' seconds');
    presets.forEach(btn => btn.setAttribute('aria-pressed', String(Number(btn.dataset.ms) === ms)));
    const counts = {};
    rows.forEach(row => {
      const key = row.dataset.run;
      const times = runs[key].completion_us;
      const count = times.filter(us => us <= ms * 1000).length;
      counts[key] = count;
      row.querySelector('b').textContent = count + '/' + times.length;
      row.querySelector('i').style.width = 100 * count / times.length + '%';
    });

    const fp = counts['FP8-4'];
    const bf = counts['BF16-4'];
    let text;
    if (bf === 64 && fp === 64) {
      text = 'All four settings met this deadline on every attempt. Both BF16 runs got the same number of clicks right.';
    } else if (fp === 64 && bf === 0) {
      text = 'With four requests in flight, all 64 FP8 responses finished on time. Every BF16 response at that load was late.';
    } else if (fp === 0 && bf === 0) {
      text = counts['FP8-1']
        ? 'Only FP8 with one request in flight met this deadline, on ' + counts['FP8-1'] + ' of 64 attempts.'
        : 'No response finished this quickly in these four runs. Try a longer wait.';
    } else {
      text = 'With four requests in flight, ' + fp + ' of 64 FP8 responses finished on time, compared with ' + bf + ' of 64 for BF16.';
    }
    if (note.textContent !== text) note.textContent = text;
  }
  slider.addEventListener('input', update);
  presets.forEach(btn => btn.addEventListener('click', () => {
    slider.value = btn.dataset.ms;
    update();
  }));
  update();
  panel.querySelector('.deadline-controls').hidden = false;
})();
