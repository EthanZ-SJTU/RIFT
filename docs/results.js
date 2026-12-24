(() => {
  'use strict';
  function init() {
    const root = document.querySelector('#method.rift-paper');
    const results = document.querySelector('#results.rift-paper');
    if (!root || !results || root.classList.contains('rp-enhanced')) return;

    [root, results].forEach(section => {
      const bar = section.querySelector('[role=tablist]');
      const buttons = Array.from(bar.querySelectorAll('[role=tab]'));
      const panels = buttons.map(b => document.getElementById(b.getAttribute('aria-controls')));
      function choose(index, focus = false) {
        buttons.forEach((b, i) => {
          const on = i === index;
          b.tabIndex = on ? 0 : -1;
          b.setAttribute('aria-selected', String(on));
          panels[i].hidden = !on;
        });
        const active = buttons[index];
        if (focus) active.focus({ preventScroll: true });
        if (bar.scrollWidth > bar.clientWidth) {
          const r = active.getBoundingClientRect(), parent = bar.getBoundingClientRect();
          if (r.left < parent.left) bar.scrollLeft += r.left - parent.left - 10;
          if (r.right > parent.right) bar.scrollLeft += r.right - parent.right + 10;
        }
      }
      buttons.forEach((b, i) => {
        b.addEventListener('click', () => choose(i));
        b.addEventListener('keydown', e => {
          const n = buttons.length;
          const index = {ArrowLeft:(i+n-1)%n, ArrowRight:(i+1)%n, Home:0, End:n-1}[e.key];
          if (typeof index === 'number') {
            e.preventDefault();
            choose(index, true);
          }
        });
      });
      section.classList.add('rp-enhanced');
      choose(0);
    });

    if ('ResizeObserver' in window) {
      results.querySelectorAll('.rp-scroll').forEach(box => {
        const hint = document.createElement('span');
        hint.className = 'rp-scroll-note';
        hint.setAttribute('aria-hidden','true');
        hint.textContent = '↔ Scroll horizontally for more columns';
        hint.hidden = true;
        box.before(hint);
        new ResizeObserver(() => {
          hint.hidden = box.scrollWidth <= box.clientWidth + 1;
        }).observe(box);
      });
    }
    const modal = root.querySelector('#rp-zoom');
    if (!modal || typeof modal.showModal !== 'function') return;
    const title = modal.querySelector('#rp-zoom-title');
    const pane = modal.querySelector('.rp-zoom-image');
    const image = pane.querySelector('img');
    const toggle = modal.querySelector('[data-zoom-size]');
    const caption = modal.querySelector('.rp-zoom-caption');
    let previousOverflow, trigger;
    function setSize(native, x = .5, y = .5) {
      pane.classList.toggle('rp-native', native);
      toggle.setAttribute('aria-pressed', String(native));
      toggle.textContent = native ? 'Fit' : '100%';
      toggle.setAttribute('aria-label', native ? 'Fit image to window' : 'Show original image size');
      pane.scrollLeft = native ? pane.scrollWidth * x - pane.clientWidth / 2 : 0;
      pane.scrollTop = native ? pane.scrollHeight * y - pane.clientHeight / 2 : 0;
    }
    function open(link) {
      trigger = link;
      const figure = link.closest('figure');
      const thumb = figure.querySelector('img');
      const name = figure.querySelector('figcaption > span').lastChild.textContent;
      title.textContent = 'Fig. ' + link.dataset.figure + ' · ' + name;
      caption.textContent = thumb.alt;
      image.alt = thumb.alt;
      image.src = thumb.currentSrc || thumb.src;
      modal.querySelector('[data-zoom-file]').href = link.href;
      previousOverflow = document.documentElement.style.overflow;
      document.documentElement.style.overflow = 'hidden';
      modal.showModal();
      setSize(false);
      const full = new Image();
      full.onload = () => {
        if (!modal.open || trigger !== link) return;
        const x = (pane.scrollLeft + pane.clientWidth / 2) / pane.scrollWidth;
        const y = (pane.scrollTop + pane.clientHeight / 2) / pane.scrollHeight;
        image.src = full.src;
        if (pane.classList.contains('rp-native')) requestAnimationFrame(() => setSize(true, x, y));
      };
      full.src = link.href;
    }
    root.querySelectorAll('a[data-figure]').forEach(link => {
      link.addEventListener('click', e => {
        if (e.ctrlKey || e.metaKey || e.altKey || e.shiftKey || e.button !== 0) return;
        e.preventDefault();
        open(link);
      });
    });
    toggle.addEventListener('click', () => setSize(!pane.classList.contains('rp-native')));
    pane.addEventListener('click', e => {
      if (pane.classList.contains('rp-native')) {setSize(false); return;}
      const r = image.getBoundingClientRect();
      const scale = Math.min(r.width / image.naturalWidth, r.height / image.naturalHeight);
      const w = image.naturalWidth * scale, h = image.naturalHeight * scale;
      const x = (e.clientX - r.left - (r.width - w) / 2) / w;
      const y = (e.clientY - r.top - (r.height - h) / 2) / h;
      setSize(true, x >= 0 && x <= 1 ? x : .5, y >= 0 && y <= 1 ? y : .5);
    });
    modal.addEventListener('click', e => {
      if (e.target !== modal) return;
      const r = modal.getBoundingClientRect();
      if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) modal.close();
    });
    modal.querySelector('[data-zoom-close]').addEventListener('click', () => modal.close());
    modal.addEventListener('close', () => {
      document.documentElement.style.overflow = previousOverflow || '';
      image.removeAttribute('src');
      if (trigger) trigger.focus({preventScroll:true});
      trigger = null;
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init, {once:true});
  else init();
})();