(() => {
  const reel = document.getElementById('intro-reel');
  if (!reel) return;
  const figure = reel.closest('figure');
  const track = reel.querySelector('.intro-reel-track');
  const viewport = reel.querySelector('.intro-reel-window');
  const originals = [...track.querySelector('.intro-reel-set').children];
  const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const animation = track.getAnimations().find(a => a.animationName === 'intro-reel-scroll');
  const duration = animation?.effect.getComputedTiming().duration;
  let active = null, frame = null, staticIndex = 0;

  let pinned = null, tap = null;
  let input = 'keyboard';
  const hover = matchMedia('(any-hover: hover)');

  function dismiss() {
    pinned = null;
    show(null);
  }

  function toggle(card) {
    pinned = pinned === card ? null : card;
    show(pinned);
  }

  function show(card) {
    if (card === active) return;
    active?.classList.remove('show-detail');
    active?.querySelector('button').setAttribute('aria-expanded', 'false');
    active = card;
    figure.classList.toggle('has-detail', Boolean(card));
    if (card) {
      card.classList.add('show-detail');
      card.querySelector('button').setAttribute('aria-expanded', 'true');
      animation?.pause();
    } else {
      if (frame === null) animation?.play();
    }
  }

  function align(index) {
    staticIndex = index;
    if (animation) animation.currentTime = duration * index / originals.length;
    else track.style.transform = `translateX(-${originals[index].offsetLeft - originals[0].offsetLeft}px)`;
  }

  track.querySelectorAll('.intro-reel-card').forEach((card, i) => {
    const index = i % originals.length;
    const label = originals[index].querySelector('video').getAttribute('aria-label');
    const video = card.querySelector('video');
    video.setAttribute('aria-label', label);
    video.muted = true;
    if (reduced) { video.autoplay = false; video.pause(); video.controls = true; }
    else video.play().catch(() => {});
    const caption = originals[index].querySelector('.demo-description');
    const detail = card === originals[index] ? caption : card.appendChild(caption.cloneNode(true));
    detail.id = 'intro-demo-description-' + i;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'demo-info';
    button.textContent = 'i';
    button.setAttribute('aria-label', 'About ' + label);
    button.setAttribute('aria-controls', detail.id);
    button.setAttribute('aria-expanded', 'false');
    if (i >= originals.length) { button.tabIndex = -1; video.tabIndex = -1; }
    card.append(button);
    button.addEventListener('focus', () => {
      if (input !== 'keyboard' || !button.matches(':focus-visible')) return;
      pinned = null;
      const box = card.getBoundingClientRect(), view = viewport.getBoundingClientRect();
      if (box.left < view.left || box.right > view.right) align(index);
      show(card);
    });
  });

  const cardAt = target => target instanceof Element && target.closest('.intro-reel-card');
  const nativeControls = target => reduced && target.matches('video[controls]');

  document.addEventListener('pointerdown', e => {
    input = e.pointerType;
    if (!track.contains(e.target)) { dismiss(); return; }
    const card = cardAt(e.target);
    if (e.isPrimary && input !== 'mouse' && card && !nativeControls(e.target)) {
      if (frame !== null) { cancelAnimationFrame(frame); frame = null; }
      tap = {id: e.pointerId, card, x: e.clientX, y: e.clientY};
      animation?.pause();
    }
  });
  document.addEventListener('pointerup', e => {
    if (!tap || tap.id !== e.pointerId) return;
    const {card, x, y} = tap;
    tap = null;
    if (Math.hypot(e.clientX - x, e.clientY - y) <= 12) {
      toggle(card);
    }
    if (!active && frame === null) animation?.play();
  });
  document.addEventListener('pointercancel', e => {
    if (!tap || tap.id !== e.pointerId) return;
    tap = null;
    if (!active && frame === null) animation?.play();
  });

  track.addEventListener('pointerover', e => {
    if (!pinned && !tap && hover.matches && e.pointerType === 'mouse' && frame === null)
      show(cardAt(e.target) || null);
  });
  track.addEventListener('pointerout', e => {
    if (!pinned && !tap && hover.matches && e.pointerType === 'mouse' && !cardAt(e.relatedTarget)) show(null);
  });
  track.addEventListener('click', e => {
    // Touch is committed on pointerup. Its compatibility click must not toggle again.
    if (e.pointerType === 'touch' || e.pointerType === 'pen' || e.sourceCapabilities?.firesTouchEvents) return;
    if (e.detail !== 0 && input !== 'mouse') return;
    const card = cardAt(e.target);
    if (!card || nativeControls(e.target)) return;
    if (e.detail !== 0 && input === 'mouse') { pinned = null; show(card); }
    else toggle(card);
  });
  document.addEventListener('focusin', e => {
    if (input === 'keyboard' && !track.contains(e.target)) dismiss();
  });
  document.addEventListener('keydown', e => {
    input = 'keyboard';
    if (e.key === 'Escape') dismiss();
  });

  function move(direction) {
    dismiss();
    if (!animation) {
      align((staticIndex + direction + originals.length) % originals.length);
      return;
    }
    if (frame !== null) cancelAnimationFrame(frame);
    animation.pause();
    const from = Number(animation.currentTime) || 0;
    const started = performance.now();
    function tick(now) {
      const progress = Math.min(1, (now - started) / 420);
      const eased = 1 - (1 - progress) ** 3;
      animation.currentTime = (from + direction * duration / originals.length * eased + duration) % duration;
      if (progress < 1) frame = requestAnimationFrame(tick);
      else { frame = null; if (!active) animation.play(); }
    }
    frame = requestAnimationFrame(tick);
  }
  reel.querySelector('.intro-reel-prev').addEventListener('click', () => move(-1));
  reel.querySelector('.intro-reel-next').addEventListener('click', () => move(1));
})();
