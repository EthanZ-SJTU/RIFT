(() => {
'use strict';
const $=s=>document.querySelector(s),all=s=>Array.from(document.querySelectorAll(s));
const film=$('#film'),watch=$('.watch'),vid=$('#inset'),range=$('#time');
const clip=$('#pool-film'),modal=$('#pool-dialog'),shortLink=$('#short-link');
const chapters=all('.index-list [data-at]');

// Keep captions below the measured data. Full-screen playback uses native cues.
const subtitleSelect=$('#language'),captionBox=$('#spoken');
const tracks=Array.from(film.textTracks);
function paintCaption(){
 const k=Number(subtitleSelect.value),track=tracks[k];
 captionBox.hidden=!track||track.mode!=='hidden';
 captionBox.lang=track?.language||'en';
 captionBox.textContent=track?.activeCues?.[0]?.text||'';
}
function chooseCaptions(){
 const k=Number(subtitleSelect.value);
 const native=Boolean(document.fullscreenElement||film.webkitDisplayingFullscreen);
 tracks.forEach((track,i)=>{track.mode=i===k?(native?'showing':'hidden'):'disabled'});
 paintCaption()
}
tracks.forEach(track=>track.addEventListener('cuechange',paintCaption));
subtitleSelect.addEventListener('change',chooseCaptions);
document.addEventListener('fullscreenchange',chooseCaptions);
film.addEventListener('webkitbeginfullscreen',chooseCaptions);
film.addEventListener('webkitendfullscreen',chooseCaptions);
film.textTracks.addEventListener('change',()=>{
 const on=tracks.findIndex(track=>track.mode==='showing');
 if(on>=0){subtitleSelect.value=String(on);paintCaption()}
 else if(tracks.every(track=>track.mode==='disabled')){subtitleSelect.value='-1';paintCaption()}
});
let activeChapter=-1,pendingChapter=null;
function highlightChapter(time){
 const n=chapters.reduce((chosen,b,i)=>time>=Number(b.dataset.at)?i:chosen,0);
 if(n===activeChapter)return;
 activeChapter=n;
 chapters.forEach((b,i)=>{if(i===n)b.setAttribute('aria-current','true');else b.removeAttribute('aria-current')})
}
function playFilm(at){
 if(typeof at==='number'){
  highlightChapter(at);
  if(film.readyState>=1){pendingChapter=null;film.currentTime=at}
  else pendingChapter=at;
 }
 film.play().catch(e=>{
  if(e.name!=='AbortError'){watch.hidden=true;film.controls=true}
 })
}
film.controls=false;
const requestedTime=Number(new URLSearchParams(location.search).get('t'));
const initialTime=requestedTime===120?116:requestedTime; // Previous six-method chapter links
if(initialTime>0&&chapters.some(b=>Number(b.dataset.at)===initialTime)){
 highlightChapter(initialTime);
 if(film.readyState>=1)film.currentTime=initialTime;
 else pendingChapter=initialTime;
}
watch.onclick=()=>playFilm(film.ended?0:undefined);
film.addEventListener('loadedmetadata',()=>{
 if(pendingChapter!==null){film.currentTime=pendingChapter;pendingChapter=null}
});
film.addEventListener('play',()=>{watch.hidden=true;film.controls=true;vid.pause();clip.pause()});
film.addEventListener('timeupdate',()=>highlightChapter(film.currentTime));
film.addEventListener('seeked',()=>highlightChapter(film.currentTime));
film.addEventListener('ended',()=>{watch.hidden=false;film.controls=false});
film.addEventListener('error',()=>{watch.hidden=true;film.controls=true});
chapters.forEach(button=>button.onclick=()=>{
 playFilm(Number(button.dataset.at));
 const box=film.getBoundingClientRect();
 if(box.top<0||box.bottom>innerHeight)film.scrollIntoView({block:'center'})
});
shortLink.addEventListener('click',e=>{
 if(!modal.showModal||e.altKey||e.ctrlKey||e.shiftKey||e.metaKey||e.button!==0)return;
 e.preventDefault();film.pause();vid.pause();
 modal.showModal();
 if(clip.readyState>=1)clip.currentTime=0;
 clip.play().catch(()=>{clip.controls=true})
});
modal.querySelector('button').onclick=()=>modal.close();
modal.addEventListener('close',()=>{clip.pause();shortLink.focus({preventScroll:true})});
modal.addEventListener('click',e=>{
 if(e.target!==modal)return;
 const b=modal.getBoundingClientRect();
 if(e.clientX<b.left||e.clientX>b.right||e.clientY<b.top||e.clientY>b.bottom)modal.close()
});
const vp=$('#viewport'),cv=$('#cloud'),overlay=$('#route'),bg=$('#grid'),ctx=overlay.getContext('2d'),gc=bg.getContext('2d');
const labels={rift:'RIFT',da3:'DA3',vggt:'VGGT',omega:'VGGT-Ω',map:'MapAnything',wat:'Wat3R',cut:'CUT3R'};
let gl=cv.getContext('webgl',{alpha:true,premultipliedAlpha:false,antialias:false,preserveDrawingBuffer:true}),buf,pr,cpu;
if(gl){
 const shader=(type,src)=>{const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s};
 pr=gl.createProgram();
 gl.attachShader(pr,shader(gl.VERTEX_SHADER,'attribute vec3 xyz;attribute vec3 hue;uniform vec3 origin,u,v,z;uniform float scale,pt;uniform vec2 dim,offset;varying vec3 color;void main(){vec3 q=xyz-origin;float d=dot(q,z);vec2 xy=vec2(dot(q,u),dot(q,v))*scale+offset;gl_Position=vec4(xy/dim*vec2(2.,-2.)+vec2(-1.,1.),d*.018,1.);gl_PointSize=pt;color=hue*clamp(1.0-d*.10,.6,1.17);}'));
 gl.attachShader(pr,shader(gl.FRAGMENT_SHADER,'precision mediump float; varying vec3 color;void main(){vec2 d=gl_PointCoord-.5;if(dot(d,d)>.25)discard;gl_FragColor=vec4(color,1.);}'));
 gl.linkProgram(pr);if(!gl.getProgramParameter(pr,gl.LINK_STATUS))throw Error('WebGL link failed');
 gl.useProgram(pr);gl.enable(gl.DEPTH_TEST);gl.clearColor(0,0,0,0);
 buf=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buf);
}else cpu=cv.getContext('2d');
const loc=n=>gl.getUniformLocation(pr,n);
const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const add=(a,b,s=1)=>a.map((x,i)=>x+s*b[i]);
const clamp=(x,a,b)=>Math.min(b,Math.max(a,x));
const rgbMap=[[27,55,105],[36,84,157],[49,134,196],[52,177,195],[55,206,187],[123,232,188],[233,231,151],[249,159,84],[246,103,76],[246,128,126]];
const hz=[-.38,-.255,-.193,-.147,-.08,.025,.14,.33,.52,.8];
// Display indices address the cut video. Binary poses and point births still use the original recording.
const sourceFrames=[],sections=[];
const sourceClock=document.createElement('span');sourceClock.id='source-clock';$('#context').append(sourceClock);
range.disabled=true;
let meta,frame=0,method='rift',loaded='',data=null,token=0,started=false,w,h,dpr,zoom=1,yaw=3.96,pitch=.63,pan=[0,0],rAF=0;
const req=()=>{if(!rAF)rAF=requestAnimationFrame(draw)};
let center=[.67,.7,0],scale=1;
function resize(){
 const rect=vp.getBoundingClientRect();dpr=Math.min(window.devicePixelRatio||1,2);
 w=Math.round(rect.width*dpr);h=Math.round(rect.height*dpr);
 for(const el of [cv,bg,overlay]){el.width=w;el.height=h}
 if(gl)gl.viewport(0,0,w,h);req()
}
new ResizeObserver(resize).observe(vp);resize();
function pack(raw,display,layer){
 const frames=meta.source.length,poses=new Float32Array(display),bytes=new Uint8Array(raw,frames*48),arr=new Int16Array(raw,frames*48);
 if(poses.length!==sourceFrames.length*12||bytes.byteLength!==layer.size*12)throw Error('Invalid point data');
 const n=layer.size,xyz=new Float32Array(n*9),birth=new Uint16Array(n);
 for(let i=0,j=0;i<n;i++,j+=9){
  const x=arr[i*6]*layer.unit,y=arr[i*6+1]*layer.unit,z=arr[i*6+2]*layer.unit;
  birth[i]=arr[i*6+3];xyz[j]=x;xyz[j+1]=y;xyz[j+2]=z;
  const k=i*12+8,l=clamp(((bytes[k]+bytes[k+1]+bytes[k+2])/3-134)*.003+1,.62,1.24);
  let a=1;while(a<9&&z>hz[a])a++;
  const t=clamp((z-hz[a-1])/(hz[a]-hz[a-1]),0,1);
  for(let c=0;c<3;c++){xyz[j+3+c]=((1-t)*rgbMap[a-1][c]+t*rgbMap[a][c])*l/255;xyz[j+6+c]=bytes[k+c]/255}
 }
 return {poses,xyz,birth,n}
}
function attr(name,off){const a=gl.getAttribLocation(pr,name);gl.enableVertexAttribArray(a);gl.vertexAttribPointer(a,3,gl.FLOAT,false,36,off)}
function countThrough(i){let a=0,b=data.n;while(a<b){const m=(a+b)>>1;if(data.birth[m]<=i)a=m+1;else b=m}return a}
function place(i){const k=i*12,p=data.poses;return [p[k+3],p[k+7],p[k+11]]}
function stroke(c,xy,color,size,dash=[]){
 if(xy.length<2)return;c.beginPath();c.setLineDash(dash);c.moveTo(...xy[0]);for(let i=1;i<xy.length;i++)c.lineTo(...xy[i]);
 c.lineWidth=size*dpr;c.strokeStyle=color;c.lineCap='round';c.lineJoin='round';c.stroke();c.setLineDash([])
}
function circle(xy,r,color){ctx.beginPath();ctx.arc(...xy,r*dpr,0,Math.PI*2);ctx.fillStyle=color;ctx.fill()}
function draw(){
 rAF=0;if(!data||loaded!==method||!w)return;
 const co=Math.cos(yaw),si=Math.sin(yaw),ct=Math.cos(pitch),st=Math.sin(pitch);
 const u=[co,si,0],v=[si*st,-co*st,-ct],z=[-si*ct,co*ct,-st];
 scale=Math.min(w/(w/dpr<610?4.45:4.8),h/2.85)*zoom;
 const offset=[w*(w/dpr<610?.5:.425)+pan[0]*dpr,h*(w/dpr<610?.47:.51)+pan[1]*dpr];
 const project=x=>{const q=add(x,center,-1);return [offset[0]+dot(q,u)*scale,offset[1]+dot(q,v)*scale]};
 gc.clearRect(0,0,w,h);ctx.clearRect(0,0,w,h);
 for(let j=-10;j<=10;j++){
  const step=zoom<.47?1:.5,g=j*step;
  for(const ln of [[[-10,g,-.3],[10,g,-.3]],[[g,-10,-.3],[g,10,-.3]]])stroke(gc,ln.map(project),'rgba(125,199,221,.105)',.8)
 }
 const n=$('#grow').checked?countThrough(sourceFrames[frame]):data.n,camColor=$('#color').checked;
 if(gl){
  gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
  for(const [name,val] of Object.entries({origin:center,u,v,z}))gl.uniform3fv(loc(name),val);
  gl.uniform2f(loc('dim'),w,h);gl.uniform2fv(loc('offset'),offset);gl.uniform1f(loc('scale'),scale);
  gl.uniform1f(loc('pt'),clamp(2.45*dpr*Math.sqrt(zoom),1.35,7.2*dpr));
  attr('xyz',0);attr('hue',camColor?24:12);gl.drawArrays(gl.POINTS,0,n)
 }else{
  const pix=cpu.createImageData(w,h),a=pix.data,bufDepth=new Float32Array(w*h).fill(Infinity),f=data.xyz,col=camColor?6:3;
  for(let i=0;i<n;i++){
   const j=i*9,x=f[j]-center[0],y=f[j+1]-center[1],q=f[j+2]-center[2];
   const xx=Math.round(offset[0]+(x*u[0]+y*u[1])*scale),yy=Math.round(offset[1]+(x*v[0]+y*v[1]+q*v[2])*scale);
   if(xx<0||xx>=w-2||yy<0||yy>=h-2)continue;
   const dep=x*z[0]+y*z[1]+q*z[2],d=yy*w+xx;
   if(bufDepth[d]<=dep)continue;
   bufDepth[d]=dep;const br=clamp(1-dep*.08,.6,1.15)*255;
   for(let t=0;t<4;t++){const b=4*(d+(t&1)+(t>>1)*w);a[b]=br*f[j+col];a[b+1]=br*f[j+col+1];a[b+2]=br*f[j+col+2];a[b+3]=255}
  }
  cpu.putImageData(pix,0,0)
 }
 const edge='#081a2d',ink='#ffb946';
 // Use the same display poses for the line, segment markers and moving frustum.
 const route=[];
 for(let i=0;i<=frame;i++)route.push(project(place(i)));
 stroke(ctx,route,edge,5.4);stroke(ctx,route,ink,3);
 for(const section of sections){
  if(section.start>frame)break;
  const xy=route[section.start];
  circle(xy,4,edge);circle(xy,2.6,'#fff')
 }
 {
  const ori=place(frame),p0=route[frame],rot=data.poses,base=frame*12;
  const length=clamp(52*dpr/scale,.08,.34);
  const box=[[-.84,-.47],[.84,-.47],[.84,.47],[-.84,.47]].map(([a,b])=>project(ori.map((x,j)=>x+length*(rot[base+j*4]*a+rot[base+j*4+1]*b+rot[base+j*4+2]))));
  const clr=ink;
  ctx.beginPath();ctx.moveTo(...box[0]);for(let j=1;j<4;j++)ctx.lineTo(...box[j]);ctx.closePath();ctx.fillStyle=clr+'30';ctx.fill();
  for(const [c,t] of [[edge,3.6],[clr,1.9]]){stroke(ctx,box.concat([box[0]]),c,t);for(const q of box)stroke(ctx,[p0,q],c,t*.84)}
  circle(p0,6,edge);circle(p0,4.7,'#fff');circle(p0,3.5,clr)
 }
}
function showTime(i,finished=false){
 if(!sourceFrames.length)return;
 frame=clamp(Math.round(i),0,sourceFrames.length-1);range.value=frame;
 const seconds=((finished?sourceFrames.length:frame)/meta.fps).toFixed(2);
 const original=((sourceFrames[frame]+meta.first)/meta.fps).toFixed(2);
 const total=(sourceFrames.length/meta.fps).toFixed(2);
 const j=sections.findIndex(s=>frame<=s.end);
 $('#clock').textContent=seconds+' / '+total+' s';
 sourceClock.textContent='Source '+original+' s';
 range.setAttribute('aria-valuetext','Segment '+(j+1)+', '+seconds+' seconds of '+total+', source '+original+' seconds');
 $('#segname').textContent='Segment '+(j+1)+' / '+sections.length;
 sections.forEach(({button,band},k)=>{
  button.setAttribute('aria-pressed',String(j===k));band.classList.toggle('current',j===k)
 });
 req()
}
function seek(i){
 if(!sourceFrames.length)return;
 showTime(i);
 // A small sub-frame offset prevents decoders from rounding down at a cut.
 if(vid.readyState>=1)vid.currentTime=(frame+.05)/meta.fps
}
let playLoop=0;
function playback(){
 if(vid.paused||!sourceFrames.length)return;
 showTime(Math.floor(vid.currentTime*meta.fps+.0001));
 playLoop=requestAnimationFrame(playback)
}
function toggle(){
 if(!vid.paused){vid.pause();return}
 if($('#play').disabled)return;
 film.pause();if(frame===sourceFrames.length-1)seek(0);
 vid.play().catch(e=>{if(e.name!=='AbortError'){$('#wait').hidden=false;$('#wait').textContent='Playback unavailable. Drag the timeline to inspect the map.'}})
}
vid.addEventListener('play',()=>{$('#play').setAttribute('aria-label','Pause');$('#play path').setAttribute('d','M6 4H10V20H6Z M14 4H18V20H14Z');cancelAnimationFrame(playLoop);playback()});
vid.addEventListener('pause',()=>{cancelAnimationFrame(playLoop);$('#play').setAttribute('aria-label','Play');$('#play path').setAttribute('d','M6 3L21 12L6 21Z')});
vid.addEventListener('ended',()=>showTime(sourceFrames.length-1,true));
vid.addEventListener('loadedmetadata',()=>{
 $('#play').disabled=!sourceFrames.length||!loaded;
 if(vid.paused)seek(frame)
});
vid.addEventListener('error',()=>{$('#cam').hidden=true;const status=$('#replay-status');status.textContent='Onboard video unavailable. The map can still be scrubbed.';status.hidden=false});
range.oninput=()=>{vid.pause();seek(+range.value)};
$('#speed').onchange=e=>vid.playbackRate=+e.target.value;
$('#play').onclick=toggle;
$('#camera').onchange=e=>$('#cam').hidden=!e.target.checked;
$('#grow').onchange=$('#color').onchange=req;
function viewpoint(kind='orbit'){
 [yaw,pitch]=kind==='top'?[Math.PI,Math.PI/2]:kind==='side'?[Math.PI,.08]:[3.96,.63];
 pan=[0,0];zoom=1;center=[.69,.69,.015];
 if(meta&&method!=='rift'){
  const [lo,hi]=meta.layers[method].extent;
  center=lo.map((x,j)=>(x+hi[j])/2);zoom=clamp(3.85/Math.max(hi[0]-lo[0],hi[1]-lo[1]),.12,1)
 }
 all('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===kind)));req()
}
all('[data-view]').forEach(b=>b.onclick=()=>viewpoint(b.dataset.view));$('#reset').onclick=()=>viewpoint();
async function get(url,kind){const r=await fetch(url);if(!r.ok)throw Error(r.status);return r[kind]()}
function start(){
 if(started)return;started=true;
 $('#play').disabled=true;
 get('media/camera.mp4?v=2','blob').then(movie=>{
  vid.preload='auto';vid.src=URL.createObjectURL(movie);vid.load()
 }).catch(()=>{vid.preload='auto';vid.src='media/camera.mp4?v=2';vid.load()});
 const b=$('#bands'),chap=$('#chapters');
 get('replay/index.json','json').then(o=>{
  meta=o;
  o.bounds.forEach(([a,z],j)=>{
   const start=sourceFrames.length;
   for(let original=a;original<=z;original++){
    const raw=original-o.first;
    if(o.source[raw]===1)sourceFrames.push(raw)
   }
   if(start===sourceFrames.length)throw Error('Empty recording segment');
   const end=sourceFrames.length-1;
   const band=document.createElement('span');b.append(band);
   const button=document.createElement('button');button.textContent='S'+(j+1);
   button.title='Segment '+(j+1)+' · '+(start/o.fps).toFixed(2)+' s · Source '+(a/o.fps).toFixed(2)+' s';
   button.setAttribute('aria-label',button.title);
   button.onclick=()=>{vid.pause();seek(start)};chap.append(button);
   sections.push({start,end,button,band})
  });
  if(!sourceFrames.length||sourceFrames.length!==o.source.filter(v=>v===1).length)throw Error('Invalid replay indices');
  sections.forEach(({start,end,band})=>{
   band.style.left=start/sourceFrames.length*100+'%';
   band.style.width=(end-start+1)/sourceFrames.length*100+'%'
  });
  range.min=0;range.max=sourceFrames.length-1;range.disabled=false;
  seek(sourceFrames.length-1);load(method)
 }).catch(()=>{$('#wait').textContent='Map data could not load. Reload the page to retry.'})
}
async function load(key){
 const id=++token;method=key;
 all('[data-method]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.method===key)));
 if(!meta){start();return}
 $('#wait').hidden=false;$('#wait').textContent='Loading '+labels[key]+'…';
 try{
  const [raw,display]=await Promise.all([get('replay/'+key+'.bin','arrayBuffer'),get('replay/'+key+'.display.bin?v=6','arrayBuffer')]);if(id!==token)return;
  data=pack(raw,display,meta.layers[key]);loaded=key;if(gl)gl.bufferData(gl.ARRAY_BUFFER,data.xyz,gl.STATIC_DRAW);
  $('#pathkey').textContent=labels[key]+' path';
  $('#play').disabled=vid.readyState<1;
  $('#methodnote').textContent='Gold traces the '+labels[key]+' camera path. White dots mark segment starts.';
  viewpoint();showTime(frame);$('#wait').hidden=true
 }catch(e){if(id===token){$('#wait').textContent='Unable to load '+labels[key]+'. Select the method again to retry.';console.error(e)}}
}
all('[data-method]').forEach(b=>b.onclick=()=>load(b.dataset.method));
const contacts=new Map();
overlay.onpointerdown=e=>{overlay.setPointerCapture(e.pointerId);contacts.set(e.pointerId,[e.clientX,e.clientY])};
overlay.onpointerup=overlay.onpointercancel=overlay.onlostpointercapture=e=>contacts.delete(e.pointerId);
overlay.oncontextmenu=e=>e.preventDefault();
function orbit(dx,dy){yaw-=dx*.008;pitch=clamp(pitch+dy*.007,-1.48,Math.PI/2);all('[data-view]').forEach(b=>b.setAttribute('aria-pressed','false'));req()}
function magnify(f){zoom=clamp(zoom*f,.07,8);req()}
overlay.onpointermove=e=>{
 const prev=contacts.get(e.pointerId);if(!prev)return;
 const dx=e.clientX-prev[0],dy=e.clientY-prev[1];
 if(contacts.size===2){
  const other=[...contacts].find(x=>x[0]!==e.pointerId)[1];
  magnify(Math.hypot(e.clientX-other[0],e.clientY-other[1])/Math.max(1,Math.hypot(prev[0]-other[0],prev[1]-other[1])))
 }else if(e.shiftKey||e.buttons===2){pan[0]+=dx;pan[1]+=dy;req()}else orbit(dx,dy);
 contacts.set(e.pointerId,[e.clientX,e.clientY])
};
overlay.addEventListener('wheel',e=>{e.preventDefault();magnify(Math.exp(-clamp(e.deltaY,-200,200)*.0015))},{passive:false});
overlay.onkeydown=e=>{
 const actions={ArrowLeft:()=>orbit(-12,0),ArrowRight:()=>orbit(12,0),ArrowDown:()=>orbit(0,-12),ArrowUp:()=>orbit(0,12),Home:()=>viewpoint(),'+':()=>magnify(1.14),'=':()=>magnify(1.14),'-':()=>magnify(.87),' ':toggle};
 if(actions[e.key]){e.preventDefault();actions[e.key]()}
};
if('IntersectionObserver' in window){const o=new IntersectionObserver(es=>{if(es.some(e=>e.isIntersecting)){start();o.disconnect()}},{rootMargin:'600px'});o.observe(vp)}else start()
})();