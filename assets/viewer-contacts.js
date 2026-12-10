/* Recorded PhysDuo pair decisions only. Frame labels name the resulting pose. */
(() => {
  'use strict';
  function build(trace, frames, objectCount, {includeRepairs=false}={}){
    const unavailable={at:()=>({available:false,pairs:[],candidatePairs:[],gatePairs:[]})};
    if(!trace||trace.version!==1||typeof trace.source!=='string'||!trace.source.trim()||
      !['hard','probability'].includes(trace.gate_kind)||!Array.isArray(trace.frames))return unavailable;
    if(trace.gate_kind==='probability'&&(!Number.isFinite(trace.gate_threshold)||trace.gate_threshold<0||trace.gate_threshold>1))return unavailable;
    const decisions=new Map(),labels=new Set(frames);
    const flag=value=>value===true||value===false||value===0||value===1;
    for(const entry of trace.frames){
      if(!entry||!labels.has(entry.frame)||decisions.has(entry.frame)||!Array.isArray(entry.pairs))return unavailable;
      const pairs=[],candidatePairs=[],gatePairs=[],seen=new Set();
      for(const output of entry.pairs){
        if(!output||!Array.isArray(output.objects)||output.objects.length!==2)return unavailable;
        const [i,j]=output.objects,key=`${i}:${j}`,gate=output.gate;
        if(!Number.isInteger(i)||!Number.isInteger(j)||i<0||i>=j||j>=objectCount||seen.has(key))return unavailable;
        seen.add(key);
        if(!Number.isFinite(gate)||gate<0||gate>1||!flag(output.broad_phase_trigger)||
          (output.force_broad_phase!==undefined&&!flag(output.force_broad_phase))||
          (trace.gate_kind==='hard'&&gate!==0&&gate!==1))return unavailable;
        const gateOpen=trace.gate_kind==='hard'?gate===1:gate>trace.gate_threshold;
        const candidate=!!output.broad_phase_trigger;
        const active=gateOpen&&(candidate||!!output.force_broad_phase);
        // applied_gate is the model's final gate, including broad-phase hold.
        if(output.applied_gate!==undefined&&(!Number.isFinite(output.applied_gate)||
          output.applied_gate<0||output.applied_gate>1||(output.applied_gate>0)!==active))return unavailable;
        if(candidate)candidatePairs.push([i,j]);
        if(gateOpen)gatePairs.push([i,j]);
        if(active)pairs.push([i,j]);
      }
      const neuralPairs=pairs.slice(),repairEvents=[];
      if(includeRepairs&&entry.residual_repair!==undefined){
        const repair=entry.residual_repair;
        if(!repair||repair.kind!=='convex_cloud_position_repair'||!Number.isInteger(repair.passes)||repair.passes<1||!Array.isArray(repair.events))return unavailable;
        for(const event of repair.events){
          if(!event||!Array.isArray(event.objects)||event.objects.length!==2)return unavailable;
          const [i,j]=event.objects;
          const vector=v=>Array.isArray(v)&&v.length===3&&v.every(Number.isFinite);
          if(!Number.isInteger(i)||!Number.isInteger(j)||i<0||i>=j||j>=objectCount||
            !Number.isInteger(event.pass_index)||event.pass_index<0||event.pass_index>=repair.passes||
            !Number.isFinite(event.depth_before)||!Number.isFinite(event.depth_after)||event.depth_after<0||event.depth_before<=event.depth_after||
            !vector(event.translation_i)||!vector(event.translation_j)||
            ![...event.translation_i,...event.translation_j].some(v=>v!==0))return unavailable;
          repairEvents.push(event);
          if(!pairs.some(([a,b])=>a===i&&b===j))pairs.push([i,j]);
        }
      }
      decisions.set(entry.frame,{pairs,candidatePairs,gatePairs,...(includeRepairs?{neuralPairs,repairEvents}:{})});
    }
    return {at:frame=>({available:decisions.has(frame),...(decisions.get(frame)||{pairs:[],candidatePairs:[],gatePairs:[]})})};
  }
  // Deterministic display envelope: no inferred events and no future-frame lookahead.
  function recentApplied(stream,frames,index,fadeFrames){
    const levels=new Map();
    if(!stream||!Number.isFinite(fadeFrames)||fadeFrames<=0)return levels;
    const now=frames[index];
    for(let k=index;k>=0;k--){
      const age=now-frames[k];if(age>=fadeFrames)break;
      const event=stream.at(frames[k]);if(!event?.available)continue;
      const strength=Math.pow(1-age/fadeFrames,2);
      for(const pair of event.pairs)for(const object of pair)levels.set(object,Math.max(levels.get(object)||0,strength));
    }
    return levels;
  }
  window.PhysDuoContacts={build,recentApplied};
})();
