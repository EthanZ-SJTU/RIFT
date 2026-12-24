'use strict';
(() => {
  const $ = s => document.querySelector(s);
  const $$ = s => [...document.querySelectorAll(s)];
  const methods = [
    ['gt', 'Pool reference', '#9aafbf'], ['RIFT_ours', 'RIFT (ours)', '#33dfc2'],
    ['DA3', 'DA3', '#ff995d'], ['VGGT', 'VGGT', '#b69dff'],
    ['VGGT_Omega', 'VGGT-Ω', '#f681bc'], ['MapAnything', 'MapAnything', '#9acf57'],
    ['Wat3R_Ren', 'Wat3R', '#f2cb57'], ['CUT3R', 'CUT3R', '#f67475']
  ].map(([id, name, color], i) => ({id, name, color, active:i<2}));
  const beamColors = ['#ff5c6e','#32d9a0','#6fa9ff'];
  const segments = [[28,34.233],[36.133,37.3],[45.2,47.3],[52.267,53.3],[56.933,58.5],[66.933,71.7],[74,74.9]];
  const plot = $('.plot'), canvas = $('#cloud'), lines = $('#overlay'), ctx = lines.getContext('2d');
  const seek = $('#seek'), play = $('#play'), still = $('#still'), loading = $('#loading');
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));
  const subtract = (a,b) => a.map((v,i) => v-b[i]);
  const add = (a,b) => a.map((v,i) => v+b[i]);
  const mul = (a,s) => a.map(v => v*s);
  const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
  const transform = (m,p) => [0,1,2].map(i => dot(m[i],p) + m[i][3]);
  const clampTime = t => clamp(t,fd.t[0],fd.t.at(-1));
  const fmt = x => x.toFixed(2) + ' s';
  const rgb = hex => [1,3,5].map(i => parseInt(hex.slice(i,i+2),16)/255);
  const view = {mode:'oblique', az:1, el:0.68, center:[0,0,0], width:1, height:1, dpr:1, scale:1, span:4};
  let rig, fd, request, current=0, pose, stamp=0, playing=false, lastTick=0, dirty=true;
  let resizeReady=false, bufferDirty=true, nextImage=0;
  function invalidate(reproject=true) { dirty=true; if(reproject) bufferDirty=true; }
  function bytes(text) {
    const s=atob(text), b=new Uint8Array(s.length);
    for(let i=0;i<s.length;i++) b[i]=s.charCodeAt(i);
    return b;
  }
  function decode(item) {
    const points=new Float32Array(bytes(item.b64).buffer);
    const colors=bytes(item.b64c), path=new Float32Array(bytes(item.b64p).buffer);
    if(points.length!==item.n*3 || colors.length!==points.length || path.length!==item.nc*3)
      throw Error('Unexpected segment data');
    return {points, colors, path};
  }

  // Orthographic pool coordinates: z is up. The overlays use exactly the same
  // basis as the point shader. WebGL is optional for machines without a GPU.
  let gl=canvas.getContext('webgl',{alpha:true,antialias:false,premultipliedAlpha:false});
  const cpu=gl?null:canvas.getContext('2d');
  let program, loc={};
  function initGL() {
    program=gl.createProgram();
    for(const [type,src] of [[gl.VERTEX_SHADER,`
      attribute vec3 position, color;
      uniform vec3 center, right, up, normal, tint;
      uniform float size, chroma, brightness;
      varying vec3 shade;
      void main(){
        vec3 q=position-center;
        gl_Position=vec4(dot(q,right),dot(q,up),-dot(q,normal)/90.,1.);
        gl_PointSize=size;
        float luminance=dot(color,vec3(.25,.60,.15));
        shade=brightness*mix(tint*(.55+.72*luminance),color,chroma);
      }`],[gl.FRAGMENT_SHADER,`
      precision mediump float;
      varying vec3 shade;
      void main(){
        vec2 xy=gl_PointCoord-.5;
        if(dot(xy,xy)>.27) discard;
        gl_FragColor=vec4(shade,1.);
      }`]]){
      const shader=gl.createShader(type);
      gl.shaderSource(shader,src);gl.compileShader(shader);
      if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program,shader);gl.deleteShader(shader);
    }
    gl.linkProgram(program);gl.useProgram(program);
    if(!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    for(const key of ['center','right','up','normal','tint','size','chroma','brightness'])
      loc[key]=gl.getUniformLocation(program,key);
    for(const key of ['position','color']){
      loc[key]=gl.getAttribLocation(program,key);
      gl.enableVertexAttribArray(loc[key]);
    }
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(0,0,0,0);
    methods.forEach(m=>m.buffers=null);
  }
  if(gl) {
    initGL();
    canvas.addEventListener('webglcontextlost',e=>{e.preventDefault(); pause();});
    canvas.addEventListener('webglcontextrestored',()=>{initGL();invalidate();});
  }
  function drawClouds(){
    const active=methods.filter(m=>m.active);
    const natural=$('#palette').value==='rgb';
    const {right,up,normal,center,width,height,scale,dpr}=view;
    const pointSize=parseFloat($('#size').value);
    if(gl){
      gl.viewport(0,0,canvas.width,canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniform3fv(loc.center,center);gl.uniform3fv(loc.normal,normal);
      gl.uniform3fv(loc.right,mul(right,2*scale/width));
      gl.uniform3fv(loc.up,mul(up,2*scale/height));
      gl.uniform1f(loc.chroma,natural?1:0);
    }else cpu.clearRect(0,0,width,height);
    for(const m of active){
      const ghost=m.id==='gt'&&active.length>1;
      const radius=pointSize*(ghost ? .68 : 1);
      const brightness=ghost ? .52 : 1;
      if(gl) {
        if(!m.buffers) m.buffers=[m.points,m.colors].map(data=>{
          const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
          gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);
          return b;
        });
        if(m===active[1] && active[0].id==='gt') gl.clear(gl.DEPTH_BUFFER_BIT);
        gl.uniform3fv(loc.tint,rgb(m.color));
        gl.uniform1f(loc.brightness,brightness);gl.uniform1f(loc.size,radius*dpr);
        gl.bindBuffer(gl.ARRAY_BUFFER,m.buffers[0]);
        gl.vertexAttribPointer(loc.position,3,gl.FLOAT,false,0,0);
        gl.bindBuffer(gl.ARRAY_BUFFER,m.buffers[1]);
        gl.vertexAttribPointer(loc.color,3,gl.UNSIGNED_BYTE,true,0,0);
        gl.drawArrays(gl.POINTS,0,m.points.length/3);
      }else{
        cpu.fillStyle=m.color;cpu.globalAlpha=brightness;
        const arr=m.points,col=m.colors;
        for(let i=0;i<arr.length;i+=3) {
          const x=arr[i]-center[0],y=arr[i+1]-center[1],z=arr[i+2]-center[2];
          const u=width/2+scale*(x*right[0]+y*right[1]+z*right[2]);
          const v=height/2-scale*(x*up[0]+y*up[1]+z*up[2]);
          if(u<0||u>width||v<0||v>height)continue;
          if(natural)cpu.fillStyle='rgb('+col[i]+','+col[i+1]+','+col[i+2]+')';
          cpu.fillRect(u-radius/2,v-radius/2,radius,radius);
        }
        cpu.globalAlpha=1;
      }
    }
    const n=active.reduce((a,m)=>a+m.points.length/3,0);
    $('#counts').textContent=n?n.toLocaleString('en-US')+' points':'No layers selected';
  }
  function basis(){
    const {az,el,width,height,span}=view;
    const a=Math.cos(az), b=Math.sin(az), c=Math.cos(el), d=Math.sin(el);
    view.normal=[a*c,b*c,d];view.right=[-b,a,0];view.up=[-a*d,-b*d,c];
    view.scale=Math.min(width,height)/span;
  }
  function project(p) {
    const rel=subtract(p,view.center);
    return [view.width/2+view.scale*dot(rel,view.right),view.height/2-view.scale*dot(rel,view.up)];
  }
  function mark(points,color,width=1,fill=''){
    ctx.beginPath();
    points.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));
    if(fill){ctx.fillStyle=fill;ctx.fill();}
    ctx.strokeStyle=color;ctx.lineWidth=width;ctx.stroke();
  }
  function overlay(){
    const {width,height,scale}=view;
    ctx.clearRect(0,0,width,height);
    ctx.lineJoin='round';ctx.lineCap='round';
    for(const m of methods){
      if(!m.active||!m.path.length)continue;
      const points=[];
      for(let i=0;i<m.path.length;i+=3)points.push(project(m.path.subarray(i,i+3)));
      mark(points,'#071823d9',5.5);mark(points,m.color,2.7);
    }
    const local=p=>project(transform(pose,p));
    const origin=local([0,0,0]);
    if($('#beams').checked){
      const tan=Math.tan(rig.half_angle_deg*Math.PI/180);
      rig.sensors.forEach((sensor,j)=>{
        const length=fd.sonar[current][j]; if(!(length>0))return;
        const center=sensor.center_m;
        const endpoint=add(center,mul(sensor.dir_cam,length));
        const apex=local(center),radius=length*tan;
        const ring=Array.from({length:49},(_,i)=>{
          const a=i*Math.PI/24;
          return local(add(endpoint,[Math.cos(a)*radius,Math.sin(a)*radius,0]));
        });
        const axis=local(endpoint),normal=[apex[1]-axis[1],axis[0]-apex[0]];
        const sides=ring.map(q=>dot2(q,normal));
        const p=ring[sides.indexOf(Math.min(...sides))],q=ring[sides.indexOf(Math.max(...sides))];
        const c=beamColors[j];
        mark([p,apex,q],c,1.45,c+'33');mark(ring,c,1.7,c+'37');
      });
    }
    if($('#camera').checked){
      const k=fd.K[current], d=.16;
      const corners=[[0,0],[fd.width,0],[fd.width,fd.height],[0,fd.height]].map(([u,v])=>
        local([(u-k[0][2])*d/k[0][0],(v-k[1][2])*d/k[1][1],d]));
      corners.forEach(p=>mark([origin,p],'#f5ffffcf',1.2));
      mark([...corners,corners[0]],'#f7ffff',1.5,'#d3faff21');
      ctx.beginPath();ctx.arc(...origin,5,0,Math.PI*2);
      ctx.fillStyle='#ffcf65';ctx.fill();ctx.strokeStyle='#0c202e';ctx.lineWidth=1.8;ctx.stroke();
    }
    const choices=[.01,.02,.05,.1,.2,.5,1,2,5,10,20];
    const unit=choices.find(u=>u*scale>=45)||20;
    const x=20, y=height-17, end=x+scale*unit;
    ctx.shadowColor='#00151e';ctx.shadowBlur=4;
    mark([[x,y-4],[x,y],[end,y],[end,y-4]],'#e0edf2',1.5);
    ctx.font='12px ui-monospace, monospace';ctx.fillStyle='#e0edf2';
    ctx.fillText(unit+' m',x,y-9);ctx.shadowBlur=0;
  }
  function dot2(a,b){return a[0]*b[0]+a[1]*b[1];}
  function setActiveView(mode) {
    view.mode=mode;
    $$('[data-view]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.view===mode));
  }
  function follow(){
    const a=[pose[0][2],pose[1][2],pose[2][2]];
    view.az=Math.atan2(-a[1],-a[0])+.32;view.el=.5;
    view.center=transform(pose,[0,0,.89]);view.span=2.1;
  }
  function fit(mode='oblique',all=false){
    setActiveView(mode);
    if(mode==='follow'){follow();invalidate();return;}
    [view.az,view.el]={oblique:[2.12,.78],top:[-Math.PI/2,Math.PI/2],side:[0,.04]}[mode];
    basis();
    let layers=methods.filter(m=>m.active&&(all||m.id!=='gt'));
    if(!layers.length)layers=[methods[0]];
    const lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
    for(const m of layers){
      for(const p of [m.points,m.path])for(let i=0;i<p.length;i+=3)
        for(let j=0;j<3;j++){lo[j]=Math.min(lo[j],p[i+j]);hi[j]=Math.max(hi[j],p[i+j]);}
    }
    view.center=mul(add(lo,hi),.5);
    let unit=0;
    for(const m of layers)for(const p of [m.points,m.path])for(let i=0;i<p.length;i+=3){
      const q=[p[i]-view.center[0],p[i+1]-view.center[1],p[i+2]-view.center[2]];
      unit=Math.max(unit,Math.abs(dot(q,view.right))/view.width,Math.abs(dot(q,view.up))/view.height);
    }
    view.span=Math.max(1,2.27*unit*Math.min(view.width,view.height));
    invalidate();
  }
  function drawFootprints(){
    const overlay=$('#footprints'), c=overlay.getContext('2d');
    c.setTransform(2,0,0,2,0,0);
    c.clearRect(0,0,fd.width,fd.height);
    if(!$('#beams').checked)return;
    const K=fd.K[current], tan=Math.tan(rig.half_angle_deg*Math.PI/180);
    rig.sensors.forEach((sensor,j)=>{
      const distance=fd.sonar[current][j];
      if(!(distance>0))return;
      const [x,y,z]=add(sensor.center_m,mul(sensor.dir_cam,distance));
      const u=K[0][0]*x/z+K[0][2],v=K[1][1]*y/z+K[1][2];
      c.beginPath();c.ellipse(u,v,K[0][0]*distance*tan/z,K[1][1]*distance*tan/z,0,0,2*Math.PI);
      c.fillStyle=beamColors[j]+'22';c.fill();
      c.strokeStyle='#0c192b99';c.lineWidth=3.6;c.stroke();
      c.strokeStyle=beamColors[j];c.lineWidth=2.1;c.stroke();
    });
  }
  function drawSample(idx){
    current=idx;pose=fd.poses_w[idx];
    const preview=new Image(), id=++nextImage;
    preview.onload=()=>{
      if(id!==nextImage)return;
      still.src=preview.src;still.hidden=false;drawFootprints();
    };
    preview.src='data:image/jpeg;base64,'+fd.jpg[idx];
    $('#sample').textContent=fmt(fd.t[idx]);
    $('#xyz').textContent=[0,1,2].map(i=>pose[i][3].toFixed(2)).join(' / ');
    $$('#ranges output').forEach((o,j)=>{const d=fd.sonar[idx][j];o.textContent=d>0?d.toFixed(2)+' m':'—';});
    if(view.mode==='follow')follow();
    invalidate(view.mode==='follow');
  }
  function setClock(t,force=false){
    stamp=clampTime(t);
    seek.value=stamp;
    $('#time').textContent=fmt(stamp);
    let idx=0;
    while(idx+1<fd.t.length && stamp>(fd.t[idx]+fd.t[idx+1])*.5)idx++;
    if(force||idx!==current)drawSample(idx);
  }
  function pause(){
    playing=false;
    play.setAttribute('aria-label','Play segment');
    play.querySelector('path').setAttribute('d','M5 3l12 7-12 7z');
  }
  function togglePlay(){
    if(!fd||play.disabled)return;
    if(playing){pause();return;}
    if(stamp>=fd.t.at(-1))setClock(fd.t[0]);
    lastTick=performance.now();playing=true;
    play.setAttribute('aria-label','Pause segment');
    play.querySelector('path').setAttribute('d','M5 3h3v14H5zm7 0h3v14h-3z');
  }
  async function loadSegment(n){
    pause();
    if(request)request.abort();
    const controller=new AbortController();
    request=controller;
    play.disabled=seek.disabled=true;
    loading.hidden=false;loading.textContent='Loading segment '+n+'…';
    $$('#segments button').forEach(b=>b.setAttribute('aria-pressed',+b.dataset.n===n));
    const get=async name=>{
      const r=await fetch('viewer_data/'+name+'.json',{signal:controller.signal});
      if(!r.ok)throw Error(r.status+' '+name);
      return r.json();
    };
    try {
      const [data,frames,calibration]=await Promise.all([get('viewer_mseg'+n),get('frames_mseg'+n),rig||get('rig')]);
      if(controller.signal.aborted)return;
      const layers=methods.map(m=>decode(data[m.id]));
      if(!frames.t?.length||!['poses_w','K','jpg','sonar'].every(k=>frames[k]?.length===frames.t.length))throw Error('Invalid frame sequence');
      for(const [i,m] of methods.entries()){
        if(gl&&m.buffers)m.buffers.forEach(b=>gl.deleteBuffer(b));
        Object.assign(m,layers[i],{buffers:null});
      }
      fd=frames;rig=calibration;
      seek.min=fd.t[0];seek.max=fd.t.at(-1);
      play.disabled=seek.disabled=false;
      $('#end').textContent=fmt(fd.t.at(-1));
      $('#footprints').width=2*fd.width;$('#footprints').height=2*fd.height;
      setClock(fd.t[0],true);
      resize();fit('oblique');
      loading.hidden=true;
    } catch(err) {
      if(controller.signal.aborted)return;
      console.error(err);
      loading.textContent='Could not load segment '+n+'. ';
      const again=document.createElement('button');again.textContent='Retry';again.onclick=()=>loadSegment(n);loading.append(again);
    }
  }
  function resize(){
    view.width=Math.max(1,plot.clientWidth);view.height=Math.max(1,plot.clientHeight);
    view.dpr=Math.min(2,window.devicePixelRatio||1);
    for(const c of [canvas,lines]){c.width=Math.round(view.width*view.dpr);c.height=Math.round(view.height*view.dpr);}
    ctx.setTransform(view.dpr,0,0,view.dpr,0,0);
    if(cpu)cpu.setTransform(view.dpr,0,0,view.dpr,0,0);
    resizeReady=true;invalidate();
  }
  function draw(now) {
    if(playing && fd){
      const delta=Math.max(0,now-lastTick)*.001*Number($('#speed').value);
      lastTick=now;
      setClock(stamp+delta);
      if(stamp>=fd.t.at(-1))pause();
    }
    if(fd&&dirty&&resizeReady) {
      basis();
      if(bufferDirty)drawClouds();
      overlay();dirty=bufferDirty=false;
    }
    requestAnimationFrame(draw);
  }

  segments.forEach(([a,b],idx)=>{
    const tab=document.createElement('button');
    tab.dataset.n=idx+1;
    tab.setAttribute('aria-label','Segment '+(idx+1)+', '+fmt(a)+' to '+fmt(b));
    tab.innerHTML='S'+(idx+1)+' <span>'+a.toFixed(1)+'–'+b.toFixed(1)+' s</span>';
    tab.onclick=()=>loadSegment(idx+1);$('#segments').append(tab);
  });
  methods.forEach((m,i)=>{
    const label=document.createElement('label');
    label.style.setProperty('--dot',m.color);
    label.innerHTML='<input type="checkbox"><span class="swatch"></span>'+m.name;
    const check=label.firstChild;
    check.checked=m.active;
    check.onchange=()=>{
      m.active=check.checked;
      if(fd && view.mode!=='follow' && view.mode!=='orbit')fit(view.mode);
      else invalidate();
    };
    $('#methods').append(label);
  });
  $('#ranges').innerHTML=['Left','Center','Right'].map((name,j)=>
    '<span style="--dot:'+beamColors[j]+'"><small>'+name+'</small><output>—</output></span>').join('');
  $('#reset').onclick=()=>{
    $$('#methods input').forEach((box,i)=>{box.checked=methods[i].active=i<2;});
    $('#palette').value='method';
    if(fd)fit();
  };
  $('#palette').onchange=()=>invalidate();
  $$('[data-view]').forEach(b=>b.onclick=()=>fd&&fit(b.dataset.view));
  $('#fit').onclick=()=>fd&&fit(['top','side'].includes(view.mode)?view.mode:'oblique',true);
  $('#camera').onchange=()=>invalidate(false);
  $('#beams').onchange=()=>{if(fd)drawFootprints();invalidate(false);};
  $('#size').oninput=()=>invalidate();
  play.onclick=togglePlay;
  seek.oninput=()=>{pause();if(fd)setClock(Number(seek.value));};
  seek.onkeydown=e=>{
    if(!fd||!['ArrowLeft','ArrowRight'].includes(e.key))return;
    e.preventDefault();pause();
    setClock(fd.t[clamp(current+(e.key==='ArrowRight'?1:-1),0,fd.t.length-1)]);
  };
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause();});

  // One pointer orbits, a secondary button pans, two fingers pan and zoom.
  const pointers=new Map();
  function orbit(dx,dy){
    setActiveView('orbit');
    view.az-=dx*.007;view.el=clamp(view.el+dy*.007,-1.54,Math.PI/2);
    invalidate();
  }
  function zoom(factor){
    setActiveView('orbit');view.span=clamp(view.span*factor,.15,70);invalidate();
  }
  function pan(dx,dy){
    setActiveView('orbit');
    view.center=add(view.center,add(mul(view.right,-dx/view.scale),mul(view.up,dy/view.scale)));
    invalidate();
  }
  plot.oncontextmenu=e=>e.preventDefault();
  plot.onpointerdown=e=>{
    if(!fd)return;
    plot.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,[e.clientX,e.clientY]);
  };
  plot.onpointermove=e=>{
    const prev=pointers.get(e.pointerId);
    if(!prev||!view.right)return;
    const cur=[e.clientX,e.clientY],dx=cur[0]-prev[0],dy=cur[1]-prev[1];
    if(pointers.size===2){
      const other=[...pointers.entries()].find(([id])=>id!==e.pointerId)[1];
      const before=Math.hypot(...subtract(other,prev)),after=Math.hypot(...subtract(other,cur));
      if(before>1&&after>1)zoom(before/after);
      pan(dx*.5,dy*.5);
    }else if(e.buttons===2||e.shiftKey||e.buttons===4)pan(dx,dy);
    else orbit(dx,dy);
    pointers.set(e.pointerId,cur);
  };
  plot.onpointerup=plot.onpointercancel=plot.onlostpointercapture=e=>pointers.delete(e.pointerId);
  plot.addEventListener('wheel',e=>{
    if(!fd)return;
    e.preventDefault();zoom(Math.exp(clamp(e.deltaY*(e.deltaMode===1 ? .035 : .0011),-.7,.7)));
  },{passive:false});
  plot.onkeydown=e=>{
    const actions={ArrowLeft:()=>orbit(-12,0),ArrowRight:()=>orbit(12,0),ArrowUp:()=>orbit(0,12),ArrowDown:()=>orbit(0,-12),
      '+':()=>zoom(.83),'=':()=>zoom(.83),'-':()=>zoom(1.2),' ':togglePlay};
    if(fd&&Object.hasOwn(actions,e.key)){e.preventDefault();actions[e.key]();}
  };
  new ResizeObserver(resize).observe(plot);
  resize();loadSegment(1);requestAnimationFrame(draw);
})();