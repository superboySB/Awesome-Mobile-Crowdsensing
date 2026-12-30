const el = id => document.getElementById(id);
const bar = el('timeline'), play = el('play'), camera = el('camera'), surface = el('surface');
const {geo, extent} = JSON.parse(el('record').textContent);
const [[west, south], [east, north]] = geo.bounds;
let local = 0, [x, y, width, height] = rects[0];
const centre = [x + width/2, y + height/2];
let timer = 0, z = 1, dx = 0, dy = 0, drag = null;
const css = document.head.appendChild(document.createElement('style'));

function update() {
  const frame = parts[Number(bar.value)];
  el('markers').innerHTML = frame[local];
  el('panel').innerHTML = frame[2];
  el('at').textContent = bar.value+' / '+bar.max;
}
function stop() { clearInterval(timer); timer=0; play.textContent='播放'; }
function run() {
  if (bar.value===bar.max) bar.value=0;
  update();
  play.textContent='暂停';
  timer=setInterval(()=>{bar.stepUp(); update(); if(bar.value===bar.max) stop();}, 1000/+el('speed').value);
}
play.onclick=()=>timer ? stop() : run();
bar.oninput=()=>{stop(); update();};
el('next').onclick=()=>{stop(); bar.stepUp(); update();};
el('back').onclick=()=>{stop(); bar.stepDown(); update();};
el('speed').onchange=()=>{if(timer){stop(); run();}};
document.querySelectorAll('[data-layer]').forEach(input=>input.onchange=()=>{
  css.textContent=Array.from(document.querySelectorAll('[data-layer]:not(:checked)'))
    .map(item=>'.'+item.dataset.layer+'{display:none}').join('');
});
el('save').onclick=()=>{
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([el('record').textContent],{type:'application/json'}));
  a.download='trace.json';
  a.click();
  setTimeout(()=>URL.revokeObjectURL(a.href),4000);
};
function coordinates([u,v]) {
  const a=((u-dx)/z-x)/width, b=((v-dy)/z-y)/height;
  const lon=west+(east-west)*a, lat=north-(north-south)*b;
  el('coord').textContent=local
    ? 'UCS   X '+(extent[0]*a).toFixed(1)+' m   Y '+(extent[1]*(1-b)).toFixed(1)+' m'
    : '参照经度 '+lon.toFixed(5)+'°   纬度 '+lat.toFixed(5)+'°';
}
el('projection').onchange=()=>{
  local=el('projection').selectedIndex;
  [x,y,width,height]=rects[local];
  for(const [key,value] of Object.entries({x,y,width,height})) el('clip').setAttribute(key,value);
  el('fixed').innerHTML=fixed[local];
  el('reference').setAttribute('display',local?'none':'inline');
  el('metric').setAttribute('display',local?'inline':'none');
  document.querySelector('.basemap').setAttribute('display',local?'none':'inline');
  document.querySelector('[data-layer=basemap]').disabled=Boolean(local);
  zoom(1);
  update();
};
function drawMap() {
  dx=Math.max((1-z)*(x+width),Math.min(dx,(1-z)*x));
  dy=Math.max((1-z)*(y+height),Math.min(dy,(1-z)*y));
  camera.setAttribute('transform','translate('+dx+' '+dy+') scale('+z+')');
  el('zoom').textContent=z.toFixed(1)+'×';
  const px = z * width / (local?extent[0]:geo.metres[0]);
  const metres = [1000,500,250,200,100,50,25,20,10,5].find(m=>m*px<=92);
  el('distance').textContent=(local?'UCS ':'底图 ')+(metres===1000?'1 km':metres+' m');
  el('scale').setAttribute('d','M0 0v5h'+(metres*px)+'v-5');
  coordinates(centre);
}
function zoom(newZ,[u,v]=centre) {
  newZ=Math.max(1,Math.min(8,newZ));
  dx=u-(u-dx)*newZ/z;
  dy=v-(v-dy)*newZ/z;
  z=newZ;
  drawMap();
  coordinates([u,v]);
}
function point(event) {
  const p=new DOMPoint(event.clientX,event.clientY).matrixTransform(el('scene').getScreenCTM().inverse());
  return [p.x,p.y];
}
el('in').onclick=()=>zoom(z*1.5);
el('out').onclick=()=>zoom(z/1.5);
el('reset').onclick=()=>zoom(1);
surface.onwheel=e=>{e.preventDefault(); zoom(z*Math.exp(-e.deltaY*.0015),point(e));};
surface.onpointerdown=e=>{
  if(!e.isPrimary || e.button!==0) return;
  surface.setPointerCapture(e.pointerId);
  drag=point(e);
};
surface.onpointermove=e=>{
  if(!e.isPrimary) return;
  const p=point(e);
  if(drag) {
    dx+=p[0]-drag[0]; dy+=p[1]-drag[1]; drag=p;
    drawMap();
  }
  if(p[0]>=x && p[0]<=x+width && p[1]>=y && p[1]<=y+height) coordinates(p);
};
surface.onlostpointercapture=surface.onpointercancel=surface.onpointerup=()=>{drag=null;};
surface.onpointerleave=()=>coordinates(centre);
drawMap();
update();
