(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const shell = document.querySelector('.viewer-shell'), stage = $('viewer-stage'), canvas = $('mesh-canvas');
  const themes = {light:{background:0xf7f4ee,floor:0xe2e4e7,gridCenter:0xc7cbd0,grid:0xd1d5d9}, dark:{background:0x0f141b,floor:0x1c232d,gridCenter:0x343d4a,grid:0x29313c}};
  const theme = () => themes[document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'];
  const palette = [0x5796cb,0xdfb93f,0xd97168,0x73b16b,0xdf9651,0x50b7c5,0xcf769e,0xb5875c,0xa17bcc,0xb9b34d];
  const playbackLoopSeconds = 3;
  const state = {started:false, loading:false, frame:0, playing:false, trails:true, trailMethod:'visible', yaw:Math.PI/4, pitch:.48, radius:12, target:null, extent:5, dragging:false, lastTime:0, dirty:true, inView:false};
  let gtSurfaceDepth;
  let renderer, scene, camera, world, floorGroup, data, geometries=[], nodes=[], paths=[], requestVersion=0;
  const cache = new Map();
  let pairContacts, multiToiContacts, physicsRows=[], contactSignature='';
  const selected = () => [...document.querySelectorAll('.viewer-methods input:checked')].map(i=>i.value).filter(method=>data?.methods[method]);
  const sceneSelect = $('viewer-scene');
  const methodInputs = [...document.querySelectorAll('.viewer-methods input')];
  const preferredMethods = new Set(methodInputs.filter(input=>input.checked).map(input=>input.value));
  const lastScenes = new Map();
  const hybridUI=PhysDuoHybrid.create(frame=>{pause();state.frame=frame;drawFrame();});
  let manifest, activeTraining='pair', activeEval='movib', activeDataset='MOVi-B', activeTimestep=1;
  const names={self:'Self',pair:'Pair',movia:'MOVi-A',movib:'MOVi-B',movis:'MOVi-S'};
  function fetchJSON(path){
    if(!cache.has(path)){
      const result=new Promise((resolve,reject)=>{
        const script=document.createElement('script');
        script.src='assets/data/interactive-selected-20261115/'+path+'.js?v=hybrid-2143076342ed';
        script.onload=()=>{
          const data=script.sceneData;
          script.remove();
          if(data)resolve(data);
          else reject(Error('The scene data is incomplete. Please extract the entire ZIP.'));
        };
        script.onerror=()=>{
          script.remove();
          reject(Error('Could not load the scene data. Please extract the entire ZIP.'));
        };
        document.head.append(script);
      }).catch(error=>{cache.delete(path);throw error;});
      cache.set(path,result);
    }
    return cache.get(path);
  }
  function currentEntry(id=sceneSelect.value){
    return manifest?.exports.find(e=>e.train===activeTraining&&e.evaluation===activeEval&&e.scene===id&&e.stride===activeTimestep);
  }
  function updateTimestepControls(){
    $('viewer-timesteps').querySelectorAll('button').forEach(button=>{
      const stride=+button.dataset.timestep;
      button.disabled=!manifest?.exports.some(e=>e.train===activeTraining&&e.evaluation===activeEval&&e.stride===stride);
      button.classList.toggle('active',stride===activeTimestep);
      button.setAttribute('aria-pressed',String(stride===activeTimestep));
    });
    $('viewer-setting-summary').textContent='Same training settings for all methods';
  }
  function selectSetting(train,evalKey){
    if(!manifest)return;
    const previousEval=activeEval,previousScene=sceneSelect.value;
    lastScenes.set(`${activeTraining}/${activeEval}`,sceneSelect.value);
    activeTraining=train;
    const allowed=manifest.settings.filter(x=>x.train===train).map(x=>x.evaluation);
    activeEval=allowed.includes(evalKey)?evalKey:allowed[0];activeDataset=names[activeEval];
    $('viewer-train').value=activeTraining;$('viewer-train').disabled=false;
    [...$('viewer-eval').options].forEach(option=>{option.disabled=!allowed.includes(option.value);option.title=option.disabled?'No saved evaluation for this training setting':'';});
    $('viewer-eval').value=activeEval;$('viewer-eval').disabled=false;
    sceneSelect.replaceChildren(...manifest.scenes[activeEval].map(id=>{
      const entry=manifest.exports.find(e=>e.train===activeTraining&&e.evaluation===activeEval&&e.scene===id);
      return new Option(`Scene ${id} · ${entry.objects} ${entry.objects===1?'object':'objects'}`,id);
    }));
    sceneSelect.value=lastScenes.get(`${activeTraining}/${activeEval}`)||(previousEval===activeEval&&manifest.scenes[activeEval].includes(previousScene)?previousScene:manifest.scenes[activeEval][0]);sceneSelect.disabled=false;
    updateTimestepControls();
    if(state.started)changeScene();
  }
  $('viewer-train').addEventListener('change',()=>selectSetting($('viewer-train').value,activeEval));
  $('viewer-eval').addEventListener('change',()=>selectSetting(activeTraining,$('viewer-eval').value));
  $('viewer-timesteps').querySelectorAll('button').forEach(button=>button.addEventListener('click',()=>{
    const stride=+button.dataset.timestep;
    if(button.disabled||stride===activeTimestep)return;
    activeTimestep=stride;updateTimestepControls();if(state.started)changeScene();
  }));
  const manifestReady=fetchJSON('manifest.json').then(value=>{
    manifest=value;selectSetting('pair','movib');return manifest;
  }).catch(error=>{message(error.message,true);throw error;});
  function typed(encoded, Type) {
    const raw=atob(encoded),buffer=new ArrayBuffer(raw.length),bytes=new Uint8Array(buffer);
    for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
    return new Type(buffer);
  }
  async function loadData(id){
    const train=activeTraining,evalKey=activeEval,stride=activeTimestep;
    await manifestReady;
    const entry=manifest.exports.find(e=>e.train===train&&e.evaluation===evalKey&&e.scene===id&&e.stride===stride);
    if(!entry)throw Error('No saved result for this setting.');
    const poses=await fetchJSON(entry.file);
    const geometry=await fetchJSON(poses.geometry);
    if(poses.id!==geometry.id||Object.values(poses.methods).some(tracks=>tracks.length!==geometry.objects.length||tracks.some(track=>track.length!==poses.frames.length)))throw Error('Result geometry and poses do not match.');
    return {...geometry,...poses,setting:{train:entry.train,evaluation:entry.evaluation,stride:entry.stride}};
  }
  function buildPhysics(){
    const metadata=data.physics||[]; physicsRows=data.objects.map((obj,i)=>{const row=document.createElement('tr');row.style.setProperty('--object-color','#'+palette[i%palette.length].toString(16).padStart(6,'0'));const label=document.createElement('th');label.textContent=`Obj ${i+1}`;label.style.color='#'+palette[i%palette.length].toString(16).padStart(6,'0');row.append(label);for(const property of ['mass','friction','restitution']){const cell=document.createElement('td'),value=metadata[i]?.[property];cell.title=metadata[i]?.[property+'Source']||'';cell.textContent=Number.isFinite(value)?value.toLocaleString('en-US',{minimumFractionDigits:property==='mass'?3:0,maximumFractionDigits:property==='mass'?3:2}):'—';row.append(cell);}return row;});
    $('viewer-physics-list').replaceChildren(...physicsRows);$('viewer-physics').hidden=false;if(!physicsUserChoice)setPhysicsExpanded(defaultPhysicsExpanded());
  }
  const mobilePhysics=matchMedia('(max-width:650px)');let physicsUserChoice=false;
  function defaultPhysicsExpanded(){
    return !mobilePhysics.matches&&methodInputs.some(input=>['Ours','Ours-Hybrid'].includes(input.value)&&input.checked&&!input.disabled);
  }
  function setPhysicsExpanded(expanded){
    const button=$('viewer-physics-toggle'),body=$('viewer-physics-body');
    button.setAttribute('aria-expanded',String(expanded));
    button.setAttribute('aria-label',expanded?'Collapse physical properties':'Expand physical properties');
    button.title=expanded?'Collapse physical properties':'Expand physical properties';
    button.textContent=expanded?'−':'+';body.hidden=!expanded;
    $('viewer-physics').classList.toggle('is-collapsed',!expanded);
  }
  mobilePhysics.addEventListener('change',()=>{if(!physicsUserChoice)setPhysicsExpanded(defaultPhysicsExpanded())});
  $('viewer-physics-toggle').addEventListener('click',()=>{physicsUserChoice=true;setPhysicsExpanded($('viewer-physics-toggle').getAttribute('aria-expanded')!=='true')});
  $('viewer-collision-source').addEventListener('change',()=>{if(data)drawFrame();});
  function updateContacts(index){
    const isPair=activeDataset==='Pair', visibleMethods=selected();
    const source=visibleMethods.includes('Ours')?'Ours':null;
    const stream=source?(isPair?pairContacts:multiToiContacts):null;
    const entry=stream?.at(data.frames[index]);
    const available=!!entry?.available,pairs=available?entry.pairs:[],applied=new Set(pairs.flat());
    const step=data.frames[1]-data.frames[0]||1;
    const seconds=playbackLoopSeconds;
    const fadeFrames=Math.max(step,0.65*(data.frames.at(-1)+step)/seconds);
    const glow=window.PhysDuoContacts?.recentApplied(stream,data.frames,index,fadeFrames)||new Map();
    nodes.forEach(({mesh,method,objectIndex})=>{
      const strength=method===source&&visibleMethods.includes(source)?(glow.get(objectIndex)||0):0;
      mesh.material.emissive?.set(strength>0?0x33a86d:0);
      if(mesh.material.emissiveIntensity!==undefined)mesh.material.emissiveIntensity=.55*strength;
    });
    physicsRows.forEach((row,i)=>{
      row.classList.toggle('is-proximate',false);row.classList.toggle('is-gate-open',false);
      row.classList.toggle('is-colliding',available&&applied.has(i));
      row.style.backgroundColor=`rgba(51,168,109,${.18*(glow.get(i)||0)})`;
    });
    const contacts=$('viewer-contacts');contacts.hidden=false;
    if(!available){contacts.hidden=true;contacts.replaceChildren();return;}
    let shownPairs=pairs,strength=1;
    if(!shownPairs.length){
      for(let k=index-1;k>=0;k--){
        const age=data.frames[index]-data.frames[k];if(age>=fadeFrames)break;
        const recent=stream?.at(data.frames[k]);
        if(recent?.available&&recent.pairs.length){
          shownPairs=recent.pairs;strength=Math.pow(1-age/fadeFrames,2);break;
        }
      }
    }
    if(!shownPairs.length){contacts.replaceChildren();contacts.hidden=true;return;}
    const badge=document.createElement('span');badge.className='viewer-contact-pair viewer-contact-applied';
    const pairLabel=([i,j])=>`${i+1} ↔ ${j+1}`;
    badge.textContent=`Pair contact response: ${shownPairs.length?shownPairs.map(pairLabel).join(', '):'None'}`;
    badge.style.opacity=String(strength);
    badge.title=shownPairs.length&&!pairs.length
      ?'Recent recorded Pair contact response, fading out; no contact response at the current step.'
      :'Recorded contact response applied during this inference step; not inferred from mesh overlap.';
    contacts.replaceChildren(badge);
  }

  function message(text, retry=false){
    const status=$('viewer-status');status.replaceChildren(document.createTextNode(text));status.hidden=false;
    if(retry){const b=document.createElement('button');b.type='button';b.className='small-button';b.textContent='Retry';b.onclick=()=>state.started?changeScene():start();status.append(b);}
  }
  function setupRenderer(){
    if(!window.THREE)throw Error('The local 3D library could not be loaded.');
    renderer=new THREE.WebGLRenderer({canvas,antialias:true,powerPreference:'low-power'});
    renderer.setPixelRatio(Math.min(devicePixelRatio||1,2));
    renderer.setClearColor(theme().background,1);
    renderer.outputColorSpace=THREE.SRGBColorSpace;
    renderer.shadowMap.enabled=false;renderer.shadowMap.type=THREE.PCFSoftShadowMap;
    scene=new THREE.Scene();scene.background=new THREE.Color(theme().background);
    camera=new THREE.PerspectiveCamera(37,1,.01,1000);camera.up.set(0,0,1);
    state.target=new THREE.Vector3();
    scene.add(new THREE.HemisphereLight(0xffffff,0xcccccc,1.35));
    const key=new THREE.DirectionalLight(0xffffff,2);key.name='key';key.castShadow=false;
    key.shadow.mapSize.set(2048,2048);key.shadow.bias=-.0005;key.shadow.normalBias=.02;key.shadow.radius=4;scene.add(key);scene.add(key.target);
    const fill=new THREE.DirectionalLight(0xffffff,.4);fill.position.set(-3,4,3);scene.add(fill);
    // Queue GT surface depth after prediction colors and before the wireframe.
    gtSurfaceDepth=new THREE.MeshBasicMaterial({
      colorWrite:false,depthTest:true,depthWrite:true,transparent:true,side:THREE.DoubleSide,
      polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1,forceSinglePass:true
    });
    world=new THREE.Group();scene.add(world);floorGroup=new THREE.Group();scene.add(floorGroup);
    new ResizeObserver(resize).observe(stage);
    document.addEventListener('fullscreenchange',resize);
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault();pause();message('The 3D graphics context was interrupted. Reload the page to restore the viewer.');});
  }
  function resize(){
    if(!renderer)return;const w=Math.max(1,stage.clientWidth),h=Math.max(1,stage.clientHeight);
    renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();state.dirty=true;
  }
  function updateCamera(){
    if(!camera)return;
    camera.position.set(state.target.x+Math.cos(state.yaw)*Math.cos(state.pitch)*state.radius,state.target.y+Math.sin(state.yaw)*Math.cos(state.pitch)*state.radius,state.target.z+Math.sin(state.pitch)*state.radius);
    camera.lookAt(state.target);state.dirty=true;
  }
  function clearNodes(){
    nodes.forEach(n=>{world.remove(n.mesh);n.mesh.material.dispose();});nodes=[];
    paths.forEach(n=>{world.remove(n.line);n.line.geometry.dispose();n.line.material.dispose();});paths=[];
  }
  function clearFloor(){
    while(floorGroup.children.length){const obj=floorGroup.children[0];floorGroup.remove(obj);obj.geometry?.dispose();if(Array.isArray(obj.material))obj.material.forEach(m=>m.dispose());else obj.material?.dispose();}
  }
  function applyTheme(){
    if(!renderer)return;
    const t=theme();renderer.setClearColor(t.background,1);scene.background.set(t.background);
    const [floor,grid]=floorGroup.children;
    if(floor)floor.material.color.set(t.floor);
    if(grid){
      const next=new THREE.GridHelper(state.extent*2.5,20,t.gridCenter,t.grid);next.rotation.copy(grid.rotation);next.position.copy(grid.position);next.material.transparent=true;next.material.opacity=.42;
      floorGroup.remove(grid);grid.geometry.dispose();grid.material.dispose();floorGroup.add(next);
    }
    state.dirty=true;
  }
  document.addEventListener('physduo:themechange',applyTheme);
  function fitCamera(){
    if(!data)return;
    let methods=selected();if(!methods.length)methods=['GT'];
    const box=new THREE.Box3();
    methods.forEach(method=>data.methods[method].forEach((poses,i)=>{
      const r=geometries[i].boundingSphere.radius;
      poses.forEach(p=>{box.expandByPoint(new THREE.Vector3(p[0]-r,p[1]-r,Math.max(data.floor,p[2]-r)));box.expandByPoint(new THREE.Vector3(p[0]+r,p[1]+r,p[2]+r));});
    }));
    const size=box.getSize(new THREE.Vector3());box.getCenter(state.target);
    state.extent=Math.max(size.x,size.y,size.z,1);
    state.radius=state.extent*1.65/Math.min(1,camera.aspect);
    state.target.z=Math.max(data.floor+state.extent*.16,state.target.z*.65);
    state.yaw=Math.PI/4;state.pitch=.46;
    camera.near=state.extent*.001;camera.far=state.extent*100;camera.updateProjectionMatrix();
    clearFloor();
    const floor=new THREE.Mesh(new THREE.PlaneGeometry(state.extent*2.5,state.extent*2.5),new THREE.MeshStandardMaterial({color:theme().floor,roughness:1,metalness:0}));
    floor.position.set(state.target.x,state.target.y,data.floor-.012);floor.receiveShadow=false;floorGroup.add(floor);
    const grid=new THREE.GridHelper(state.extent*2.5,20,theme().gridCenter,theme().grid);grid.rotation.x=Math.PI/2;grid.position.copy(floor.position);grid.position.z+=.003;grid.material.transparent=true;grid.material.opacity=.42;floorGroup.add(grid);
    const key=scene.getObjectByName('key'),e=state.extent;
    key.position.set(state.target.x-e*.8,state.target.y-e,state.target.z+e*2);key.target.position.copy(state.target);
    Object.assign(key.shadow.camera,{left:-e*1.5,right:e*1.5,top:e*1.5,bottom:-e*1.5,near:.01,far:e*8});key.shadow.camera.updateProjectionMatrix();
    updateCamera();
  }
  function buildPaths(){
    paths.forEach(n=>{world.remove(n.line);n.line.geometry.dispose();n.line.material.dispose();});paths=[];
    state.dirty=true;
    if(!data||!state.trails||state.trailMethod==='none')return;
    const methods=state.trailMethod==='visible'?selected():[state.trailMethod];
    methods.forEach(method=>data.methods[method].forEach((poses,i)=>{
      const g=new THREE.BufferGeometry().setFromPoints(poses.map(p=>new THREE.Vector3(p[0],p[1],p[2])));
      const opts={color:method==='GT'?0x9ee9f5:palette[i%palette.length],transparent:true,opacity:method==='GT'?.52:.9,depthTest:false};
      const m=method==='Ours'?new THREE.LineBasicMaterial(opts):new THREE.LineDashedMaterial({...opts,dashSize:state.extent*.018,gapSize:state.extent*.01});
      const line=new THREE.Line(g,m);line.computeLineDistances();line.renderOrder=3;world.add(line);paths.push({line,method});
    }));state.dirty=true;
  }
  function buildMethods(){
    if(!data)return;clearNodes();
    const methods=selected(),predictionCount=methods.filter(m=>m!=='GT').length;
    methods.forEach(method=>{
      data.objects.forEach((obj,i)=>{
        const gtOverlay=method==='GT'&&predictionCount>0;
        let material;
        if(gtOverlay)material=new THREE.MeshBasicMaterial({color:0x9ee9f5,wireframe:true,transparent:true,opacity:.48,depthTest:true,depthWrite:false});
        else {
          const surface = ['movia','movib','movis'].includes(data.setting.evaluation)
            ? PhysDuoMaterials.surface(obj.material, renderer)
            : {roughness: obj.material === 'metal' ? .58 : .72, metalness: obj.material === 'metal' ? .08 : .01};
          material = new THREE.MeshStandardMaterial({
            ...surface, color: palette[i % palette.length], side: THREE.DoubleSide,
            transparent: predictionCount > 1, opacity: predictionCount > 1 ? .48 : 1
          });
        }
        const mesh=new THREE.Mesh(geometries[i],material);mesh.castShadow=false;mesh.receiveShadow=false;
        if(gtOverlay){
          const surface=new THREE.Mesh(geometries[i],gtSurfaceDepth);
          surface.renderOrder=1;
          mesh.add(surface);
          mesh.renderOrder=2;
        }
        const poses=data.methods[method][i].map(p=>({position:new THREE.Vector3(p[0],p[1],p[2]),rotation:new THREE.Quaternion(p[3],p[4],p[5],p[6])}));
        world.add(mesh);nodes.push({mesh,poses,method,objectIndex:i});
      });
    });
    buildPaths();drawFrame();
    $('viewer-status').hidden=methods.length>0||state.trails;
    if(!methods.length&&!state.trails)message('Select GT or a method above to show its meshes.');
  }
  function drawFrame(){
    if(!data)return;
    const step=data.frames[1]-data.frames[0]||1;
    const index=Math.max(0,Math.min(data.frames.length-1,Math.floor((state.frame-data.frames[0])/step)));
    const raw=data.frames[index];
    nodes.forEach(({mesh,poses})=>{mesh.position.copy(poses[index].position);mesh.quaternion.copy(poses[index].rotation);});
    updateContacts(index);
    hybridUI.update(index,selected().includes('Ours-Hybrid'));
    $('viewer-frame').value=raw;$('viewer-frame-label').textContent=raw;
    state.dirty=true;
  }
  function pause(){state.playing=false;$('viewer-play').textContent='▶ Play';}
  function updateMethodAvailability(){
    const source=$('viewer-collision-source');
    source.hidden=true;
    [...source.options].forEach(option=>{option.disabled=option.value!=='auto'&&!data.methods[option.value];});
    if(source.value!=='auto'&&!data.methods[source.value])source.value='auto';
    methodInputs.forEach(input=>{
      input.closest('label').hidden=activeEval==='self'&&!['GT','Ours','Ours-Hybrid'].includes(input.value);
      input.disabled=!data.methods[input.value];
      input.checked=!input.disabled&&preferredMethods.has(input.value);
    });
    const trail=$('viewer-trail-method');
    [...trail.options].forEach(option=>{option.disabled=!['visible','none'].includes(option.value)&&!data.methods[option.value];option.hidden=activeEval==='self'&&!['visible','none','GT','Ours','Ours-Hybrid'].includes(option.value);});
    if(!['visible','none'].includes(state.trailMethod)&&!data.methods[state.trailMethod]){state.trailMethod='visible';trail.value='visible';}
    $('viewer-training-note').textContent=`${names[data.setting.train]} → ${names[data.setting.evaluation]} · ${Object.keys(data.methods).filter(m=>m!=='GT').length} methods`;
    methodInputs.forEach(input=>{input.closest('label').classList.toggle('is-unavailable',input.disabled);input.closest('label').title=input.disabled?(input.value==='Ours-Hybrid'?'Hybrid results have not been exported for this scene yet':activeTimestep>1?'No native rollout at this timestep':'No matching scene in this method’s evaluation split'):(input.value==='Ours-Hybrid'?'Analytic free flight + learned Self / Pair contact dynamics':input.value==='Ours'?data.provenance.ours_version:`Train on ${names[data.setting.train]}`);});
  }
  async function changeScene(){
    const version=++requestVersion;
    state.loading=true;canvas.dataset.ready='loading';pause();hybridUI.clear();message('Loading visual meshes…');
    try{
      const loaded=await loadData($('viewer-scene').value);if(version!==requestVersion)return;
      clearNodes();geometries.forEach(g=>g.dispose());geometries=[];data={...loaded,contactKey:loaded.id};
      updateMethodAvailability();
      hybridUI.build(data);
      geometries=data.objects.map(obj=>{const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.BufferAttribute(typed(obj.vertices,Float32Array),3));g.setIndex(new THREE.BufferAttribute(typed(obj.faces,Uint32Array),1));g.computeVertexNormals();g.computeBoundingSphere();return g;});
      $('viewer-frame').min=data.frames[0];$('viewer-frame').max=data.frames.at(-1);$('viewer-frame').step=data.frames[1]-data.frames[0]||1;
      pairContacts=window.PhysDuoContacts?.build(data.contactTrace===undefined?
        window.PHYSDUO_PAIR_CONTACTS?.[data.contactKey]:data.contactTrace,data.frames,data.objects.length);
      multiToiContacts=window.PhysDuoContacts?.build(data.multiToiContactTrace,data.frames,data.objects.length,{includeRepairs:true});
      buildPhysics();
      state.frame=data.frames[0];resize();fitCamera();buildMethods();
      $('viewer-status').hidden=true;
      canvas.dataset.scene=data.id;canvas.dataset.train=data.setting.train;canvas.dataset.eval=data.setting.evaluation;canvas.dataset.stride=String(data.setting.stride);canvas.dataset.ready='true';
      state.playing=!matchMedia('(prefers-reduced-motion: reduce)').matches;$('viewer-play').textContent=state.playing?'Ⅱ Pause':'▶ Play';
    }catch(err){if(version!==requestVersion)return;message(err.message+' Try another scene.',true);canvas.dataset.ready='error';}
    finally{if(version===requestVersion)state.loading=false;}
  }
  function tick(time){
    requestAnimationFrame(tick);
    const delta=Math.min((time-state.lastTime)/1000,.1);state.lastTime=time;
    if(state.playing&&state.inView&&!document.hidden&&!state.loading){
      const step=data.frames[1]-data.frames[0]||1;
      const cycle=data.frames.at(-1)-data.frames[0]+step;
      const seconds=playbackLoopSeconds;
      state.frame=data.frames[0]+(state.frame-data.frames[0]+delta*cycle/seconds*+$('viewer-speed').value)%cycle;
      drawFrame();
    }
    if(renderer&&state.dirty&&state.inView&&!document.hidden){renderer.render(scene,camera);state.dirty=false;}
  }
  async function start(){
    if(state.started||state.starting)return;state.starting=true;
    try{await manifestReady;}catch(err){message(err.message);canvas.dataset.ready='error';state.starting=false;return;}
    try{setupRenderer();state.started=true;requestAnimationFrame(tick);await changeScene();}
    catch(err){message('3D requires WebGL. Please enable hardware acceleration or try a browser with WebGL support.',false);canvas.dataset.ready='error';console.error(err);}
    finally{state.starting=false;}
  }
  if('IntersectionObserver' in window){
    new IntersectionObserver(entries=>{state.inView=entries[0].isIntersecting;state.dirty=true;if(state.inView)start();},{rootMargin:'0px',threshold:.01}).observe(stage);
  }else{state.inView=true;start();}
  $('viewer-scene').addEventListener('change',()=>{if(state.started)changeScene();});
  methodInputs.forEach(input=>input.addEventListener('change',()=>{
    if(input.checked)preferredMethods.add(input.value);else preferredMethods.delete(input.value);
    physicsUserChoice=false;setPhysicsExpanded(defaultPhysicsExpanded());
    buildMethods();
  }));
  $('viewer-trails').addEventListener('click',()=>{
    state.trails=!state.trails;
    if(state.trails&&state.trailMethod==='none'){state.trailMethod='visible';$('viewer-trail-method').value='visible';}
    $('viewer-trails').setAttribute('aria-pressed',String(state.trails));$('viewer-trails').textContent=state.trails?'Trajectories on':'Trajectories off';buildPaths();
    if(!selected().length&&!state.trails)message('Select GT or a method above to show its meshes.');else if(data)$('viewer-status').hidden=true;
  });
  $('viewer-trail-method').addEventListener('change',()=>{
    state.trailMethod=$('viewer-trail-method').value;state.trails=state.trailMethod!=='none';
    $('viewer-trails').setAttribute('aria-pressed',String(state.trails));
    $('viewer-trails').textContent=state.trails?'Trajectories on':'Trajectories off';
    buildPaths();
    if(!selected().length&&!state.trails)message('Select GT or a method above to show its meshes.');else if(data)$('viewer-status').hidden=true;
  });
  $('viewer-frame').addEventListener('input',()=>{pause();state.frame=+$('viewer-frame').value;drawFrame();});
  $('viewer-play').addEventListener('click',()=>{if(!data||state.loading)return;if(state.playing)pause();else{state.playing=true;$('viewer-play').textContent='Ⅱ Pause';}});
  $('viewer-reset').addEventListener('click',fitCamera);
  $('viewer-fullscreen').addEventListener('click',async()=>{
    try{if(document.fullscreenElement)await document.exitFullscreen();else if(shell.requestFullscreen)await shell.requestFullscreen();else{shell.classList.toggle('expanded');resize();}}
    catch{shell.classList.toggle('expanded');resize();}
  });
  document.addEventListener('fullscreenchange',()=>{$('viewer-fullscreen').textContent=document.fullscreenElement?'Collapse ↙':'Expand ↗';});
  canvas.addEventListener('pointerdown',e=>{if(!data)return;state.dragging=true;canvas.setPointerCapture(e.pointerId);state.px=e.clientX;state.py=e.clientY;});
  canvas.addEventListener('pointermove',e=>{if(!state.dragging)return;state.yaw-=(e.clientX-state.px)*.009;state.pitch=Math.max(.05,Math.min(1.4,state.pitch+(e.clientY-state.py)*.009));state.px=e.clientX;state.py=e.clientY;updateCamera();});
  const release=()=>state.dragging=false;
  canvas.addEventListener('pointerup',release);canvas.addEventListener('pointercancel',release);canvas.addEventListener('lostpointercapture',release);
  canvas.addEventListener('wheel',e=>{if(!data)return;e.preventDefault();state.radius=Math.max(state.extent*.25,Math.min(state.extent*12,state.radius*Math.exp(e.deltaY*.001)));updateCamera();},{passive:false});
  canvas.addEventListener('keydown',e=>{
    if(!data)return;let handled=true;
    if(e.key==='ArrowLeft')state.yaw-=.1;else if(e.key==='ArrowRight')state.yaw+=.1;else if(e.key==='ArrowUp')state.pitch=Math.min(1.4,state.pitch+.1);else if(e.key==='ArrowDown')state.pitch=Math.max(.05,state.pitch-.1);else if(e.key==='+'||e.key==='=')state.radius=Math.max(state.extent*.25,state.radius*.9);else if(e.key==='-')state.radius=Math.min(state.extent*12,state.radius*1.1);else handled=false;
    if(handled){e.preventDefault();updateCamera();}
  });
})();
