(() => {
  'use strict';
  document.querySelectorAll('[data-mass-video]').forEach(select => {
    const video = select.closest('[data-scaling-card]').querySelector('video');
    select.addEventListener('change', () => {
      const playing = !video.paused;
      video.src = select.value;
      video.load();
      if (playing && !matchMedia('(prefers-reduced-motion: reduce)').matches) video.play().catch(() => {});
    });
  });
})();
