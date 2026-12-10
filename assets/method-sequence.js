// Reveal each learned primitive after the preceding example finishes once.
(() => {
  const cards=[...document.querySelectorAll('#primitives .architecture-stage')];
  const composition=document.getElementById('composition');
  if(cards.length!==2||!composition)return;
  const videos=cards.map(card=>card.querySelector('[data-primitive-video]'));
  if(videos.some(video=>!video))return;
  const parts=[...cards,composition];
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  const visible=new Set();
  let stage=-1,complete=false;
  const manuallyPaused=new Set();
  function reveal(index,animate=true){
    const part=parts[index];
    part.classList.remove('method-sequence-pending');
    part.removeAttribute('aria-hidden');part.inert=false;
    if(animate&&!motion.matches)part.classList.add('method-sequence-reveal');
  }
  function playCurrent(){
    if(stage<0||document.hidden||motion.matches)return;
    videos.forEach((video,index)=>{
      if(index<=stage&&visible.has(cards[index])&&!manuallyPaused.has(index))video.play().catch(()=>{});
    });
  }
  function showAll(){
    complete=true;stage=2;
    parts.forEach((part,index)=>reveal(index,false));
    videos.forEach(video=>video.pause());
  }
  function advance(index){
    if(complete||stage!==index)return;
    stage=index+1;reveal(stage);
    if(stage===2)complete=true;
    else playCurrent();
  }
  videos.forEach((video,index)=>{
    video.autoplay=false;video.loop=false;video.muted=true;
    const playbackRate=index===0?2:1.25;
    video.defaultPlaybackRate=playbackRate;video.playbackRate=playbackRate;
    video.pause();
    video.addEventListener('ended',()=>{
      advance(index);video.loop=true;
      if(visible.has(cards[index])&&!document.hidden&&!motion.matches&&!manuallyPaused.has(index))video.play().catch(()=>{});
    });
    video.controls=false;video.tabIndex=0;video.setAttribute('role','button');
    video.setAttribute('aria-label',(index===0?'Self dynamics':'Pairwise contact')+' animation; click or press Space to play or pause');
    const toggle=()=>{if(video.paused){manuallyPaused.delete(index);video.play().catch(()=>{});}else{manuallyPaused.add(index);video.pause();}};
    video.addEventListener('click',toggle);
    video.addEventListener('keydown',event=>{if(event.key===' '||event.key==='Enter'){event.preventDefault();toggle();}});
    video.addEventListener('error',showAll);
  });
  parts.forEach(part=>{
    part.classList.add('method-sequence-pending');
    part.setAttribute('aria-hidden','true');part.inert=true;
  });
  function checkAnchor(){
    if(location.hash==='#composition')showAll();
  }
  if(motion.matches||videos.some(video=>video.error))showAll();
  checkAnchor();
  addEventListener('hashchange',checkAnchor);
  if('IntersectionObserver' in window){
    const observer=new IntersectionObserver(entries=>{
      for(const entry of entries){
        if(entry.isIntersecting)visible.add(entry.target);
        else{visible.delete(entry.target);videos[cards.indexOf(entry.target)].pause();}
      }
      if(!complete&&stage===-1&&visible.has(cards[0])){stage=0;reveal(0);}
      playCurrent();
    },{threshold:.2});
    cards.forEach(card=>observer.observe(card));
  }else{
    cards.forEach(card=>visible.add(card));
    if(!complete){stage=0;reveal(0);playCurrent();}
  }
  document.addEventListener('visibilitychange',()=>{
    if(document.hidden)videos.forEach(video=>video.pause());else playCurrent();
  });
  motion.addEventListener('change',()=>{if(motion.matches)showAll();});
})();
