(() => {
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  if(matchMedia('(max-width:760px)').matches)document.getElementById('viewer-physics-toggle').click();
  if(reduced.matches||!('IntersectionObserver' in window))return;
  // Stage I/II and composition retain their separate video-driven sequence.
  const modules=[...document.querySelectorAll([
    '.section > h2', '#video > .intro-reel', '#video > .video-placeholder',
    '#interaction > .viewer-shell', '#architecture > h3', '#architecture > .paper-figure',
    '#benchmarks > h3', '#benchmarks > .metric-protocol-controls',
    '#benchmarks > .benchmark-figure', '#benchmarks > .table-details',
    '#scale > .scaling-transfer', '#scale > .physics-scaling',
    '.more-scenes > h3', '.more-scenes > .more-scenes-intro', '.more-scene-grid > figure',
    '#bibtex > pre', '#bibtex > .section-heading'
  ].join(','))];
  const reveal=element=>element.classList.remove('scroll-reveal-pending');
  const observer=new IntersectionObserver(entries=>entries.forEach(entry=>{
    if(entry.isIntersecting){reveal(entry.target);observer.unobserve(entry.target);}
  }),{threshold:0,rootMargin:'0px 0px -22% 0px'});
  modules.forEach(element=>{
    const rect=element.getBoundingClientRect();
    // Keep the current viewport and restored scroll positions visible immediately.
    if(rect.top<innerHeight*.78)return;
    element.classList.add('scroll-reveal','scroll-reveal-pending');
    observer.observe(element);
  });
  document.addEventListener('focusin',event=>{
    modules.filter(element=>element.contains(event.target)).forEach(element=>{reveal(element);observer.unobserve(element);});
  });
  function revealAnchor(){
    const id=decodeURIComponent(location.hash.slice(1));
    const target=id&&document.getElementById(id);
    if(target)modules.filter(element=>element===target||element.contains(target)).forEach(element=>{reveal(element);observer.unobserve(element);});
  }
  addEventListener('hashchange',revealAnchor);revealAnchor();
  reduced.addEventListener('change',()=>{
    if(reduced.matches){modules.forEach(reveal);observer.disconnect();}
  });
})();
