(() => {
  'use strict';
  const colors={observed:'#cdd3cc',free:'#8fbea4',self:'#5796cb',pair:'#dfb93f',self_pair:'#af91ba'};
  const names={observed:'Observed',free:'Free flight',self:'Self',pair:'Pair',self_pair:'Self + Pair'};
  const $=id=>document.getElementById(id);
  window.PhysDuoHybrid={create(onSeek){
    const panel=$('viewer-hybrid-routing'),rows=$('hybrid-routing-rows'),note=$('viewer-hybrid-note');
    let data=null,cursors=[],badges=[],bars=[];
    $('hybrid-routing-legend').innerHTML=Object.keys(names).map(key=>`<span><i style="background:${colors[key]}"></i>${names[key]}</span>`).join('');
    function clear(){panel.hidden=true;note.hidden=true;data=null;rows.replaceChildren();cursors=[];badges=[];bars=[];}
    function build(next){
      clear();data=next;
      if(!data.methods['Ours-Hybrid'])return;
      if(!data.hybridRouting||data.hybridRouting.length!==data.frames.length||data.hybridRouting.some(row=>row.length!==data.objects.length||row.some(key=>!names[key])))throw Error('Hybrid routing does not match the saved trajectory');
      const self=data.setting.evaluation==='self';
      note.innerHTML='<strong><span aria-hidden="true">ⓘ</span> Hybrid mode:</strong> When no floor contact is detected, we analytically compute the object\'s free-flight motion under gravity. When floor contact is detected, we use the self-dynamics model to predict motion.'+(self?'':' If objects collide, we use the pairwise contact model to revise the predicted motion.');
      const n=data.frames.length,first=data.frames[0],last=data.frames.at(-1),span=last-first;
      data.objects.forEach((object,j)=>{
        const row=document.createElement('div');row.className='hybrid-routing-row';
        const segments=data.hybridRouting.map((route,i)=>{
          const start=i===0?first:(data.frames[i-1]+data.frames[i])/2;
          const end=i===n-1?last:(data.frames[i]+data.frames[i+1])/2;
          return `<rect data-frame="${data.frames[i]}" x="${1000*(start-first)/span}" y="0" width="${1000*(end-start)/span+.05}" height="20" fill="${colors[route[j]]}"><title>Obj ${j+1} · Frame ${data.frames[i]} · ${names[route[j]]}</title></rect>`;
        }).join('');
        row.innerHTML=`<span class="hybrid-routing-object">Obj ${j+1}</span><svg class="hybrid-routing-bar" viewBox="0 0 1000 20" preserveAspectRatio="none" role="slider" tabindex="0" aria-label="Object ${j+1} hybrid routing timeline" aria-valuemin="${first}" aria-valuemax="${last}" aria-valuenow="${first}">${segments}<line x1="0" x2="0" y1="0" y2="20" stroke="#23302e" stroke-width="2" pointer-events="none"/></svg><span class="hybrid-routing-state"></span>`;
        const bar=row.querySelector('svg');
        bar.addEventListener('click',event=>{const target=event.target.closest('[data-frame]');if(target)onSeek(+target.dataset.frame);});
        bar.addEventListener('keydown',event=>{
          const index=data.frames.indexOf(+bar.getAttribute('aria-valuenow'));
          const nextIndex={ArrowLeft:Math.max(0,index-1),ArrowRight:Math.min(n-1,index+1),Home:0,End:n-1}[event.key];
          if(nextIndex!==undefined){event.preventDefault();onSeek(data.frames[nextIndex]);}
        });
        bars.push(bar);cursors.push(row.querySelector('line'));badges.push(row.querySelector('.hybrid-routing-state'));rows.append(row);
      });
    }
    function update(index,visible){
      note.hidden=!(visible&&data?.methods['Ours-Hybrid']);
      panel.hidden=note.hidden||!data?.hybridRouting;
      if(panel.hidden)return;
      const frame=data.frames[index],x=1000*(frame-data.frames[0])/(data.frames.at(-1)-data.frames[0]);
      $('hybrid-routing-frame').textContent=`Frame ${frame} · Timestep ${data.setting.stride}`;
      data.hybridRouting[index].forEach((key,j)=>{
        cursors[j].setAttribute('x1',x);cursors[j].setAttribute('x2',x);
        badges[j].textContent=names[key];badges[j].style.background=colors[key];
        bars[j].setAttribute('aria-valuenow',frame);bars[j].setAttribute('aria-valuetext',`Frame ${frame}: ${names[key]}`);
      });
    }
    return {clear,build,update};
  }};
})();
