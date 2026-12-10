(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const frames = [0, 50, 100, 200, 300, 400];
  const methods = ['Ours', 'HOPNet', 'RigidFormer', 'PhysiFormer'];
  const displayName = method => method === 'Ours' ? 'PhysDuo' : method;
  function selectButton(group, button) {
    group.querySelectorAll('button').forEach(b => {b.classList.toggle('active', b === button); b.setAttribute('aria-pressed', String(b === button));});
  }
  const themeToggle = $('theme-toggle'), systemDark = matchMedia('(prefers-color-scheme: dark)');
  function setTheme(theme, save) {
    document.documentElement.dataset.theme = theme;
    themeToggle.setAttribute('aria-pressed', String(theme === 'dark'));
    if (save) try {localStorage.setItem('physduo-theme', theme);} catch (e) {}
    document.dispatchEvent(new CustomEvent('physduo:themechange', {detail: theme}));
  }
  themeToggle.setAttribute('aria-pressed', String(document.documentElement.dataset.theme === 'dark'));
  themeToggle.addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark', true));
  systemDark.addEventListener('change', e => {
    let saved = null; try {saved = localStorage.getItem('physduo-theme');} catch (err) {}
    if (!saved) setTheme(e.matches ? 'dark' : 'light', false);
  });
  const outline = document.querySelector('.outline');
  const navLinks = [...outline.querySelectorAll('a')];
  const sections = navLinks.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  let outlineHovered=false, outlineKeyboard=false, outlineTimer;
  function updateOutlineExpansion(){
    clearTimeout(outlineTimer);
    if(outlineHovered||outlineKeyboard)outline.classList.add('is-expanded');
    else outlineTimer=setTimeout(()=>outline.classList.remove('is-expanded'),200);
  }
  outline.addEventListener('pointerenter',e=>{if(e.pointerType==='touch')return;outlineHovered=true;updateOutlineExpansion();});
  outline.addEventListener('pointerleave',()=>{outlineHovered=false;updateOutlineExpansion();});
  outline.addEventListener('pointerdown',()=>{outlineKeyboard=false;updateOutlineExpansion();});
  outline.addEventListener('focusin',e=>{outlineKeyboard=e.target.matches(':focus-visible');updateOutlineExpansion();});
  outline.addEventListener('focusout',e=>{if(!outline.contains(e.relatedTarget)){outlineKeyboard=false;updateOutlineExpansion();}});
  function updateNav() {
    const marker = window.scrollY + window.innerHeight * .3;
    const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 4;
    const active = atEnd ? sections[sections.length - 1] : [...sections].reverse().find(s => s.offsetTop <= marker) || sections[0];
    const index=sections.indexOf(active),next=sections[index+1];
    const fraction=next?Math.max(0,Math.min(1,(marker-active.offsetTop)/(next.offsetTop-active.offsetTop))):0;
    const progress=atEnd?1:(index+fraction)/Math.max(1,sections.length-1);
    outline.style.setProperty('--outline-progress',progress);
    navLinks.forEach((a,i) => {const selected = a.hash === '#' + active.id; a.classList.toggle('active', selected); a.classList.toggle('is-past',i<index); if(selected) a.setAttribute('aria-current','location'); else a.removeAttribute('aria-current');});
  }
  let scrollPending = false;
  addEventListener('scroll', () => {if(!scrollPending){scrollPending=true;requestAnimationFrame(()=>{updateNav();scrollPending=false;});}}, {passive:true});
  addEventListener('resize',updateNav);
  updateNav();
  let horizon = 0, metricTimestep = 1;
  const metricMotion=matchMedia('(prefers-reduced-motion: reduce)');
  const METRIC_DWELL=8000;
  const metricCycle={intent:!metricMotion.matches,visible:false,timer:null,generation:0};
  const metricNames = ['Position RMSE', 'Orientation RMSE', 'vIoU', 'Volume penetration', 'Momentum error'];
  const metricUnits = ['m', '°', '%', '%', ''];
  const metricDecimals = [3, 2, 1, 2, 4];
  const fmt = (value, kind) => Number.isFinite(value) ? value.toFixed(metricDecimals[kind]) : '—';
  function updateMetrics(animate=false) {
    const oldWidths=new Map();
    if(animate===true&&!metricMotion.matches){
      document.querySelectorAll('.metric-panel').forEach(panel=>panel.querySelectorAll('.metric-row').forEach(row=>{
        oldWidths.set(panel.dataset.metric+row.querySelector('.metric-name').textContent,row.querySelector('.bar-fill').style.getPropertyValue('--bar-width'));
      }));
    }
    const dataset=$('metric-dataset').value, setting=$('metric-training').value==='pair'?'pair':'target', stride=metricTimestep;
    const data=window.PHYSDUO_STRIDE_METRICS[stride][dataset][setting];
    const reportedMethods=methods.filter(m=>data[m]);
    $('metric-context').textContent=`TIMESTEP ${stride} · Frame ${frames[horizon+1]}`;
    const panels=metricNames.map((name,kind)=>{
      const values=reportedMethods.map(m=>data[m][horizon][kind]);
      const max=Math.max(...values,1e-12)*1.08;
      const best=kind===2?Math.max(...values.slice(1)):Math.min(...values.slice(1));
      const bestMethod=reportedMethods[values.indexOf(best,1)],ours=values[0];
      const leads=kind===2?ours>=best:ours<=best;
      let sentence;
      if(kind===2){const delta=ours-best;sentence=leads?`<strong>+${delta.toFixed(1)} pp</strong> vs. ${bestMethod}.`:`${bestMethod} leads by <strong>${(-delta).toFixed(1)} pp</strong>.`;}
      else {const delta=best>0?(best-ours)/best*100:0;sentence=ours===best?'Equal best result.':leads?`<strong>${delta.toFixed(1)}% lower</strong> vs. ${bestMethod}.`:`<strong>${bestMethod} leads</strong> · ${fmt(best,kind)}${metricUnits[kind]} vs. ${fmt(ours,kind)}${metricUnits[kind]}.`;}
      const bars=reportedMethods.map((m,i)=>`<div class="metric-row ${m==='Ours'?'ours':''}"><span class="metric-name">${displayName(m)}</span><div class="bar-track"><div class="bar-fill" style="--bar-width:${Math.max(.5,values[i]/max*100).toFixed(2)}%"></div></div><span class="metric-value">${fmt(values[i],kind)}${metricUnits[kind]}</span></div>`).join('');
      const direction=kind===2?'Higher is better':'Lower is better';
      const arrow=kind===2?'M12 20V4m-6 6 6-6 6 6':'M12 4v16m-6-6 6 6 6-6';
      return `<article class="metric-panel" data-metric="${kind}" aria-labelledby="metric-title-${kind}"><h4 id="metric-title-${kind}">${name} ${metricUnits[kind]?`<span>(${metricUnits[kind]})</span>`:''}<span class="metric-direction" aria-label="${direction}" title="${direction}"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${arrow}"/></svg></span></h4><div class="metric-bars">${bars}</div><div class="metric-summary ${leads?'':'baseline-leads'}">${sentence}</div></article>`;
    });
    const groups=[['Geometry Accuracy',`At frame ${frames[horizon+1]}`,'geometry',0,3],['Physical Plausibility',`Frames (${frames[horizon]}, ${frames[horizon+1]}]`,'physical',3,5]];
    $('metric-panels').innerHTML=groups.map(([title,period,cls,start,end])=>`<section class="metric-category ${cls}" aria-label="${title}"><header class="metric-category-head"><h4>${title}</h4><span>${period}</span></header><div class="metric-category-grid">${panels.slice(start,end).join('')}</div></section>`).join('');
    const settingName=setting==='pair'?'Pair-trained':`${dataset}-trained`;
    $('metrics-table').innerHTML=groups.map(([title,,cls,start,end])=>`<section class="metric-exact-group ${cls}"><h4>${title}</h4>${metricNames.slice(start,end).map((name,index)=>{const kind=start+index;return `<table><caption>${name}${metricUnits[kind]?' ('+metricUnits[kind]+')':''} ${kind===2?'↑':'↓'}</caption><thead><tr><th scope="col">Method</th>${frames.slice(1).map((f,i)=>`<th scope="col">${kind<3?'Frame '+f:'('+frames[i]+', '+f+']'}</th>`).join('')}</tr></thead><tbody>${reportedMethods.map(m=>`<tr class="${m==='Ours'?'ours':''}"><th scope="row">${displayName(m)}</th>${data[m].map((row,i)=>{const values=reportedMethods.map(method=>data[method][i][kind]);const best=kind===2?Math.max(...values):Math.min(...values);return `<td>${row[kind]===best?'<strong>':''}${fmt(row[kind],kind)}${row[kind]===best?'</strong>':''}</td>`;}).join('')}</tr>`).join('')}</tbody></table>`;}).join('')}</section>`).join('');
    $('metric-note').hidden=true;
    if(oldWidths.size)document.querySelectorAll('.metric-panel').forEach(panel=>panel.querySelectorAll('.metric-row').forEach(row=>{
      const fill=row.querySelector('.bar-fill'),previous=oldWidths.get(panel.dataset.metric+row.querySelector('.metric-name').textContent);
      if(previous&&fill.animate)fill.animate([{width:previous},{width:fill.style.getPropertyValue('--bar-width')}],{duration:450,easing:'ease-out'});
    }));
  }
  function synchronizeMetricCycle(){
    clearTimeout(metricCycle.timer);metricCycle.timer=null;
    const running=metricCycle.intent&&metricCycle.visible&&!document.hidden;
    const root=$('benchmarks');root.classList.toggle('is-cycling',running);root.dataset.autoplay=String(running);
    $('metric-autoplay').textContent=metricCycle.intent?'Ⅱ Pause':'▶ Play';
    $('metric-autoplay').setAttribute('aria-pressed',String(metricCycle.intent));
    $('metric-autoplay').setAttribute('aria-label',metricCycle.intent?'Pause horizon autoplay':'Play horizon autoplay');
    $('metric-panels').setAttribute('aria-live',metricCycle.intent?'off':'polite');
    if(!running)return;
    root.style.setProperty('--metric-dwell-time',METRIC_DWELL+'ms');
    root.style.setProperty('--metric-dwell-animation',++metricCycle.generation%2?'metric-dwell-a':'metric-dwell-b');
    metricCycle.timer=setTimeout(()=>{
      horizon=(horizon+1)%5;
      selectButton($('metric-horizons'),$('metric-horizons').querySelector(`[data-index="${horizon}"]`));
      updateMetrics(true);synchronizeMetricCycle();
    },METRIC_DWELL);
  }
  function synchronizeMetricSettings(){
    const train=$('metric-training').value, evaluation=$('metric-dataset');
    const datasets=window.PHYSDUO_STRIDE_METRICS[metricTimestep];
    [...evaluation.options].forEach(option=>{
      option.disabled=!(train==='pair'?datasets[option.value]?.pair:option.value===train&&datasets[option.value]?.target);
      option.title=option.disabled?'No reported results for this combination':'';
    });
    if(evaluation.selectedOptions[0]?.disabled)evaluation.value=[...evaluation.options].find(option=>!option.disabled).value;
  }
  ['metric-dataset','metric-training'].forEach(id=>$(id).addEventListener('change',()=>{synchronizeMetricSettings();updateMetrics();synchronizeMetricCycle();}));
  $('metric-timesteps').addEventListener('click',e=>{
    const button=e.target.closest('button[data-timestep]');if(!button||button.disabled)return;
    metricTimestep=+button.dataset.timestep;selectButton($('metric-timesteps'),button);
    synchronizeMetricSettings();updateMetrics();synchronizeMetricCycle();
  });
  $('metric-horizons').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;metricCycle.intent=false;synchronizeMetricCycle();horizon=+b.dataset.index;selectButton($('metric-horizons'),b);updateMetrics();});
  $('metric-autoplay').addEventListener('click',()=>{metricCycle.intent=!metricCycle.intent;synchronizeMetricCycle();});
  document.addEventListener('visibilitychange',synchronizeMetricCycle);
  metricMotion.addEventListener('change',()=>{if(metricMotion.matches)metricCycle.intent=false;synchronizeMetricCycle();});
  if('IntersectionObserver' in window)new IntersectionObserver(entries=>{
    metricCycle.visible=entries[0].isIntersecting;synchronizeMetricCycle();
  },{threshold:.1}).observe(document.querySelector('.benchmark-overview'));
  else metricCycle.visible=true;
  synchronizeMetricSettings();
  updateMetrics();
  synchronizeMetricCycle();
  $('copy-bibtex').addEventListener('click',async()=>{
    const value=$('bibtex-code').textContent;
    let copied=false;
    try{await navigator.clipboard.writeText(value);copied=true;}catch{
      const area=document.createElement('textarea');area.value=value;area.style.cssText='position:fixed;left:-9999px';document.body.append(area);area.select();copied=document.execCommand('copy');area.remove();
    }
    if(copied){$('copy-bibtex').textContent='Copied ✓';setTimeout(()=>{$('copy-bibtex').textContent='Copy citation';},2200);}
    else{const range=document.createRange();range.selectNodeContents($('bibtex-code'));window.getSelection().removeAllRanges();window.getSelection().addRange(range);$('copy-bibtex').textContent='Citation selected';}
  });
  const config=window.PHYSDUO_CONFIG||{};
  if(config.videoSrc){const video=$('project-video');video.src=config.videoSrc;video.hidden=false;$('video-empty').hidden=true;const play=$('project-video-play');play.hidden=false;const start=()=>{play.classList.add('is-loading');play.setAttribute('aria-label','Loading video');video.play().catch(()=>{play.classList.remove('is-loading');play.setAttribute('aria-label','Play video');});};play.addEventListener('click',start);video.addEventListener('click',()=>{if(!video.controls)start();});video.addEventListener('playing',()=>{video.classList.add('is-started');video.controls=true;play.hidden=true;play.classList.remove('is-loading');play.setAttribute('aria-label','Play video');});video.addEventListener('error',()=>{video.hidden=true;play.hidden=true;$('video-empty').hidden=false;});}
})();

// Play rendered example videos while their cards are on screen.
(() => {
  const videos=[...document.querySelectorAll('[data-scaling-video]')];
  const reducedMotion=matchMedia('(prefers-reduced-motion: reduce)');
  const visible=new Set();
  function synchronize(video){
    if(visible.has(video)&&!document.hidden&&!reducedMotion.matches){video.play().catch(()=>{});}
    else video.pause();
  }
  videos.forEach(video=>{video.muted=true;if(reducedMotion.matches)video.autoplay=false;});
  if('IntersectionObserver' in window){
    const observer=new IntersectionObserver(entries=>{for(const entry of entries){if(entry.isIntersecting)visible.add(entry.target);else visible.delete(entry.target);synchronize(entry.target);}},{threshold:.2});
    videos.forEach(video=>observer.observe(video));
  }else videos.forEach(video=>{visible.add(video);synchronize(video);});
  document.addEventListener('visibilitychange',()=>videos.forEach(synchronize));
  reducedMotion.addEventListener('change',()=>{videos.forEach(video=>{video.autoplay=!reducedMotion.matches;synchronize(video);});});
})();

// Illustrate compositional scaling without presenting a tested scene as a limit.
(() => {
  const count=document.getElementById('scaling-count');
  if(!count)return;
  const motion=matchMedia('(prefers-reduced-motion: reduce)');
  const card=count.closest('.scaling-transfer');
  const train=document.getElementById('scaling-train-count');
  const trainUnit=document.getElementById('scaling-train-unit');
  const revealContent=[card.querySelector('.scaling-counter')];
  const dotSequence=card.querySelector('.scaling-dot-sequence');
  const dots=[...dotSequence.children];
  const singleDuration=850,introDuration=1600;
  const startHold=500,growthDuration=4000,endHold=200,dotStep=400;
  const dotsStart=startHold+growthDuration+endHold;
  const cycleDuration=dotsStart+dotStep*dots.length;
  const fullCycleDuration=introDuration+cycleDuration;
  let visible=false,frame=null,elapsed=0,lastTime=null;
  function setIntroduction(active){
    if(card.classList.contains('is-introducing')===active)return;
    card.classList.toggle('is-introducing',active);
    revealContent.forEach(element=>{if(active)element.setAttribute('aria-hidden','true');else element.removeAttribute('aria-hidden');});
  }
  function setTraining(label,animate=false){
    if(train.textContent===label)return;
    train.textContent=label;
    trainUnit.textContent=label==='1'?'object':'objects';
    if(animate&&train.animate)train.animate([
      {opacity:.35,transform:'translateY(.12em)'},
      {opacity:1,transform:'translateY(0)'}
    ],{duration:280,easing:'ease-out'});
  }
  function showDots(amount){
    count.hidden=amount>0;
    dotSequence.hidden=amount===0;
    dots.forEach((dot,index)=>dot.classList.toggle('is-visible',index<amount));
  }
  function render(){
    const phase=elapsed%fullCycleDuration;
    const introducing=phase<introDuration;
    setIntroduction(introducing);
    setTraining(phase<singleDuration?'1':'2',true);
    if(introducing){showDots(0);if(count.textContent!=='3')count.textContent='3';return;}
    const countPhase=phase-introDuration;
    if(countPhase>=dotsStart){showDots(Math.floor((countPhase-dotsStart)/dotStep)+1);return;}
    showDots(0);
    const progress=Math.max(0,Math.min(1,(countPhase-startHold)/growthDuration));
    const label=Math.floor(3+1216*progress*progress).toLocaleString('en-US');
    if(count.textContent!==label)count.textContent=label;
  }
  function tick(time){
    if(lastTime!==null)elapsed+=time-lastTime;
    lastTime=time;
    render();
    frame=requestAnimationFrame(tick);
  }
  function synchronize(){
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;lastTime=null;
    const running=!motion.matches&&visible&&!document.hidden;
    card.dataset.counting=String(running);
    if(motion.matches){elapsed=0;setIntroduction(false);setTraining('1–2');showDots(dots.length);}
    else if(running)frame=requestAnimationFrame(tick);
  }
  document.addEventListener('visibilitychange',synchronize);
  motion.addEventListener('change',()=>{
    if(!motion.matches){elapsed=0;setTraining('1');count.textContent='3';showDots(0);setIntroduction(true);}
    synchronize();
  });
  setIntroduction(!motion.matches);
  if(!motion.matches)setTraining('1');
  if('IntersectionObserver' in window)new IntersectionObserver(entries=>{
    visible=entries[entries.length-1].isIntersecting;synchronize();
  },{threshold:.25}).observe(card);
  else visible=true;
  synchronize();
})();
