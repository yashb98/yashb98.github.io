// Figures and section links remain ordinary links when JavaScript is disabled.
(() => {
  const dialog = document.querySelector('.view-diagram');
  if (dialog && dialog.showModal) {
    const pane = dialog.querySelector('.pan');
    const photo = pane.querySelector('img');
    const zoom = dialog.querySelector('[data-zoom]');
    const close = dialog.querySelector('[data-close]');
    function setZoom(on) {
      pane.classList.toggle('large', on);
      zoom.textContent = on ? 'Fit diagram' : 'Zoom in';
      zoom.setAttribute('aria-pressed', String(on));
      pane.scrollTop = pane.scrollLeft = 0;
    }
    const toggle = () => setZoom(!pane.classList.contains('large'));
    zoom.addEventListener('click', toggle);
    photo.addEventListener('click', toggle);
    close.addEventListener('click', () => dialog.close());
    dialog.addEventListener('click', (e) => {
      if (e.target !== dialog) return;
      const r = dialog.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
    });
    document.querySelectorAll('.drawing a').forEach((link) => {
      link.addEventListener('click', (event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        dialog.querySelector('b').textContent = link.dataset.title;
        dialog.querySelector('p').textContent = link.nextElementSibling.textContent;
        photo.alt = link.querySelector('img').alt;
        photo.src = link.href;
        setZoom(false);
        dialog.showModal();
        close.focus({preventScroll:true});
      });
    });
  }

  document.querySelectorAll('.snippet button').forEach((button) => {
    const code = button.closest('.snippet').querySelector('code');
    button.hidden = false;
    let timer;
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        button.textContent = 'Copied';
      } catch {
        const selection = document.getSelection();
        const range = document.createRange();
        range.selectNodeContents(code);
        selection.removeAllRanges();
        selection.addRange(range);
        button.textContent = 'Code selected';
      }
      clearTimeout(timer);
      timer = setTimeout(() => {button.textContent = 'Copy code';}, 2500);
    });
  });

  document.querySelectorAll('.worked').forEach((box) => {
    const select = box.querySelector('select');
    const outcomes = box.querySelectorAll('.outcome');
    function choose() {
      outcomes.forEach((el, i) => {el.hidden = (i !== select.selectedIndex);});
    }
    select.addEventListener('change', choose);
    box.querySelector('label').hidden = false;
    box.classList.add('enabled');
    choose();
  });

  // A link to a worked example should reveal the controls on arrival.
  function openExample() {
    if (location.hash !== '#example') return;
    const example = document.querySelector('details.worked#example');
    if (example) example.open = true;
  }
  openExample();
  window.addEventListener('hashchange', openExample);

  const links = Array.from(document.querySelectorAll('.chapters a:not(.to-top)'));
  const headings = links.map((link) => document.getElementById(link.hash.slice(1)));
  let waiting = false;
  function highlight() {
    let index = -1;
    headings.forEach((el, i) => {
      if (el && el.getBoundingClientRect().top <= 115) index = i;
    });
    if (window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 5) index = links.length - 1;
    links.forEach((link, i) => {
      if (i === index) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    });
    waiting = false;
  }
  document.addEventListener('scroll', () => {
    if (!waiting) requestAnimationFrame(highlight);
    waiting = true;
  }, {passive:true});
  highlight();
  const menu = document.querySelector('.contents-small');
  menu.querySelectorAll('a').forEach((link) => {
    link.addEventListener('click', () => {menu.open = false;});
  });
  let collapsed = [];
  window.addEventListener('beforeprint', () => {
    collapsed = Array.from(document.querySelectorAll('.article > details:not([open])'));
    collapsed.forEach((el) => {el.open = true;});
  });
  window.addEventListener('afterprint', () => collapsed.forEach((el) => {el.open = false;}));
})();
