// The static page shows replay 2 and the full wait even with scripting off.
(() => {
  const plots = document.querySelector('#figure-1');
  const timer = document.querySelector('#figure-3');
  const clock = timer.querySelector('.clock');

  function enable(root, update) {
    const controls = root.querySelector('.timer-controls');
    const choices = controls.querySelectorAll('button');
    for (const button of choices) {
      button.addEventListener('click', () => {
        for (const choice of choices) {
          choice.setAttribute('aria-pressed', String(choice === button));
        }
        update(button.dataset);
      });
    }
    controls.hidden = false;
  }

  enable(plots, ({pass}) => {
    for (const plot of plots.querySelectorAll('[id^="pass"]')) {
      plot.hidden = plot.id !== 'pass' + pass;
    }
  });
  enable(timer, ({clock: start}) => {
    clock.classList.toggle('sent', start === 'sent');
    for (const label of clock.querySelectorAll('[data-ready]')) {
      label.textContent = label.dataset[start];
    }
  });
})();
