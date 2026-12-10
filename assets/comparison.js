(() => {
  'use strict';
  const $=id=>document.getElementById(id);
  const root=$('visual-comparison'),video=$('comparison-video');
  if(!root||!video)return;
  const FPS=60,LAST=400,RENDER_VERSION='2';
  const scenes={'MOVi-B_126':['126',6],'MOVi-A_1042':['1042',5],'MOVi-S_545':['545',3],'Dual_1115':['1115',2]};
  const surfaces=[...root.querySelectorAll('[data-comparison-method]')];
  const stage=$('comparison-stage'),mobile=matchMedia('(max-width:600px)');
  const layouts={
    desktop:{width:1464,height:1038,header:60,rects:[[0,0,720,600],[744,0,720,600],[0,624,472,414],[496,624,472,414],[992,624,472,414]]},
    mobile:{width:984,height:810,header:96,rects:[[0,0,480,456],[504,0,480,456],[0,480,312,330],[336,480,312,330],[672,480,312,330]]}
  };
  const longLayouts={
    desktop:{width:1952,height:554,header:80,rects:{GT:[0,0,632,554],Ours:[660,0,632,554],RigidFormer:[1320,0,632,554]}},
    mobile:{width:984,height:936,header:96,rects:{GT:[0,0,480,456],Ours:[504,0,480,456],RigidFormer:[252,480,480,456]}}
  };
  function applyLayout(){
    const long=state.stride!==1;
    const layout=(long?longLayouts:layouts)[mobile.matches?'mobile':'desktop'];
    stage.style.aspectRatio=`${layout.width}/${layout.height}`;
    // Show the video only inside the tiles so the stage background, not the
    // gutters baked into the video, fills the gaps between them.
    const shown=surfaces.map((surface,i)=>long?layout.rects[surface.dataset.comparisonMethod]:layout.rects[i]).filter(Boolean);
    const pos=(offset,size,total)=>size===total?0:offset/(total-size)*100;
    const mask={
      image:shown.map(()=>'linear-gradient(#000,#000)').join(','),
      size:shown.map(([,,w,h])=>`${w/layout.width*100}% ${h/layout.height*100}%`).join(','),
      position:shown.map(([x,y,w,h])=>`${pos(x,w,layout.width)}% ${pos(y,h,layout.height)}%`).join(',')
    };
    for(const prefix of ['mask','webkitMask'])Object.assign(video.style,{[`${prefix}Image`]:mask.image,[`${prefix}Size`]:mask.size,[`${prefix}Position`]:mask.position,[`${prefix}Repeat`]:'no-repeat'});
    surfaces.forEach((surface,i)=>{
      const rect=long?layout.rects[surface.dataset.comparisonMethod]:layout.rects[i],tile=surface.closest('figure');
      tile.hidden=!rect;if(!rect)return;
      const [x,y,w,h]=rect;
      Object.assign(tile.style,{left:`${x/layout.width*100}%`,top:`${y/layout.height*100}%`,width:`${w/layout.width*100}%`,height:`${h/layout.height*100}%`});
      tile.querySelector('figcaption').style.height=`${layout.header/h*100}%`;
      surface.style.top=`${layout.header/h*100}%`;
    });
  }
  const reduced=matchMedia('(prefers-reduced-motion: reduce)');
  const state={scene:'MOVi-B_126',stride:1,intent:!reduced.matches,visible:false,loaded:false,ready:false,restoring:true,frame:0,pendingFrame:0,lastDrawn:-1,lastControlsPaint:-Infinity,lastDescriptionPaint:-Infinity,lastVideoCallback:0,raf:null,frameCallback:null};
  root.dataset.stride='1';applyLayout();
  video.muted=true;
  function button(){
    const playing=!video.paused&&!video.ended;
    $('comparison-play').textContent=playing?'Ⅱ Pause':'▶ Play';
    $('comparison-play').setAttribute('aria-label',playing?'Pause synchronized rollout':'Play synchronized rollout');
    $('comparison-play').setAttribute('aria-pressed',String(playing));
    root.dataset.playing=String(playing);
  }
  function status(message){$('comparison-status').textContent=message;$('comparison-status').hidden=!message;}
  // Seek inside the encoded frame. A rounded frame-boundary timestamp can
  // otherwise select the preceding frame, especially the final frame 400.
  function frameTime(raw){return Math.min((raw/state.stride+.5)/(FPS/state.stride),Math.max(0,video.duration-.001));}
  function paint(mediaTime,force=false){
    if(!state.ready||video.readyState<2||video.seeking)return;
    const fps=FPS/state.stride;
    const index=mediaTime===undefined?Math.floor(video.currentTime*fps+1e-4):Math.round(mediaTime*fps);
    const raw=Math.max(0,Math.min(LAST,index*state.stride));
    state.frame=raw;
    if(!force&&raw===state.lastDrawn)return;
    const now=performance.now();
    // The native video still presents every frame. Its DOM readout needs fewer
    // updates, leaving more main-thread time for scrolling and input.
    if(!force&&now-state.lastControlsPaint<50)return;
    const describe=force||now-state.lastDescriptionPaint>=250;
    // The browser presents all five methods as one native video frame.
    // Only the controls and accessible descriptions need a frame callback.
    for(const surface of surfaces){
      const method=surface.dataset.comparisonMethod;
      surface.dataset.frame=String(raw);
      if(surface.dataset.scene!==state.scene)surface.dataset.scene=state.scene;
      if(describe)surface.setAttribute('aria-label',`${method==='Ours'?'PhysDuo':method}, ${state.scene}, timestep ${state.stride}, raw frame ${raw}`);
      if(surface.dataset.stride!==String(state.stride))surface.dataset.stride=String(state.stride);
    }
    state.lastDrawn=raw;state.lastControlsPaint=now;
    if(describe)state.lastDescriptionPaint=now;
    $('comparison-frame').value=raw;$('comparison-frame-label').textContent=raw;
    root.dataset.frame=String(raw);root.dataset.ready='true';
    if(!$('comparison-status').hidden)status('');
  }
  function tick(){
    state.raf=null;
    if(!state.visible||document.hidden||video.paused)return;
    // Keep the controls current in engines without video-frame callbacks.
    if(!video.requestVideoFrameCallback||performance.now()-state.lastVideoCallback>200)paint();
    state.raf=requestAnimationFrame(tick);
  }
  function videoFrame(now,metadata){
    state.lastVideoCallback=now;
    // A queued presentation callback can refer to a frame from before a seek
    // or responsive source change. A paused readout follows the seek position.
    if(state.visible&&!document.hidden)paint(video.paused?undefined:metadata.mediaTime);
    state.frameCallback=video.requestVideoFrameCallback(videoFrame);
  }
  if(video.requestVideoFrameCallback)state.frameCallback=video.requestVideoFrameCallback(videoFrame);
  function synchronize(){
    if(state.intent&&state.visible&&!document.hidden&&state.ready&&!video.seeking){
      const source=video.src;
      video.play().then(()=>{button();if(!video.requestVideoFrameCallback&&state.raf===null)state.raf=requestAnimationFrame(tick);}).catch(error=>{
        // Switching scenes or leaving the viewport can interrupt a pending play.
        // That interruption must not discard the user's playback preference.
        if(error.name!=='AbortError'&&video.src===source){state.intent=false;button();}
      });
    }else video.pause();
    button();
  }
  function loadScene(id){
    state.scene=id;state.frame=Math.floor(state.frame/state.stride)*state.stride;state.pendingFrame=state.frame;state.ready=false;state.restoring=true;state.loaded=true;state.lastDrawn=-1;
    root.dataset.stride=String(state.stride);$('comparison-frame').step=state.stride;
    $('comparison-frame').value=state.frame;$('comparison-frame-label').textContent=state.frame;
    video.pause();root.dataset.ready='loading';status('Loading rendered frames…');
    applyLayout();
    const [sceneId,n]=scenes[id];$('comparison-scene-label').textContent=`SCENE ${sceneId} · ${n} OBJECTS`;
    const suffix=mobile.matches?'-mobile':'';
    const prefix=state.stride===1?'':`stride${state.stride}/`;
    video.poster=`assets/video/comparison/${prefix}${id}-native${suffix}.webp?v=${RENDER_VERSION}`;
    video.src=`assets/video/comparison/${prefix}${id}-native${suffix}.mp4?v=${RENDER_VERSION}`;video.load();button();
  }
  function mediaReady(){
    if(video.readyState<2||video.seeking)return;
    if(state.restoring){
      const target=frameTime(state.pendingFrame);
      if(Math.abs(video.currentTime-target)>.0005){video.currentTime=target;return;}
      state.restoring=false;
    }
    state.ready=true;state.lastDrawn=-1;status('');paint(undefined,true);synchronize();
  }
  video.addEventListener('loadedmetadata',()=>{
    const t=frameTime(state.pendingFrame);
    if(t>0)video.currentTime=t;
  });
  video.addEventListener('loadeddata',mediaReady);
  video.addEventListener('canplay',mediaReady);
  video.addEventListener('seeked',mediaReady);
  video.addEventListener('playing',()=>{button();if(!video.requestVideoFrameCallback&&state.raf===null)state.raf=requestAnimationFrame(tick);});
  video.addEventListener('pause',()=>{button();if(state.raf!==null){cancelAnimationFrame(state.raf);state.raf=null;}paint(undefined,true);});
  video.addEventListener('error',()=>{state.ready=false;state.intent=false;root.dataset.ready='error';status('Animation could not be loaded. Select the scene again to retry.');button();});
  $('comparison-scenes').addEventListener('click',e=>{
    const b=e.target.closest('button[data-scene]');if(!b)return;
    root.querySelectorAll('#comparison-scenes button').forEach(el=>{const active=el===b;el.classList.toggle('active',active);el.setAttribute('aria-pressed',String(active));});
    loadScene(b.dataset.scene);
  });
  $('comparison-strides').addEventListener('click',e=>{
    const b=e.target.closest('button[data-stride]');if(!b)return;
    root.querySelectorAll('#comparison-strides button').forEach(el=>{const active=el===b;el.classList.toggle('active',active);el.setAttribute('aria-pressed',String(active));});
    state.stride=+b.dataset.stride;loadScene(state.scene);
  });
  $('comparison-play').addEventListener('click',()=>{
    state.intent=video.paused;
    if(!state.loaded)loadScene(state.scene);
    synchronize();
  });
  $('comparison-frame').addEventListener('input',()=>{
    state.intent=false;video.pause();
    state.frame=Math.floor(+$('comparison-frame').value/state.stride)*state.stride;state.pendingFrame=state.frame;
    state.restoring=true;state.ready=false;
    $('comparison-frame-label').textContent=state.frame;
    if(state.loaded&&video.readyState>=1)video.currentTime=frameTime(state.frame);
    else if(!state.loaded)loadScene(state.scene);
    button();
  });
  mobile.addEventListener('change',()=>{applyLayout();if(state.loaded)loadScene(state.scene);});
  document.addEventListener('visibilitychange',synchronize);
  reduced.addEventListener('change',()=>{if(reduced.matches)state.intent=false;synchronize();});
  if('IntersectionObserver'in window)new IntersectionObserver(entries=>{
    state.visible=entries[entries.length-1].isIntersecting;
    if(state.visible&&!state.loaded)loadScene(state.scene);
    synchronize();
  },{threshold:0}).observe(root);
  else{state.visible=true;loadScene(state.scene);}
})();
