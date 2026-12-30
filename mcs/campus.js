const el = id => document.getElementById(id);
const bar = el('timeline'), play = el('play'), camera = el('camera'), surface = el('surface');
const geo = JSON.parse(el('record').textContent).geo;
const [[west, south], [east, north]] = geo.bounds;
const [x, y, width, height] = rect, centre = [x + width/2, y + height/2];
let timer = 0, z = 1, dx = 0, dy = 0, drag = null;
const css = document.head.appendChild(document.createElement('style'));

function update() {
  const [map, panel] = parts[Number(bar.value)];
  el('markers').innerHTML = map;
  el('panel').innerHTML = panel;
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
  const lon=west+(east-west)*((u-dx)/z-x)/width;
  const lat=north-(north-south)*((v-dy)/z-y)/height;
  el('coord').textContent='经度 '+lon.toFixed(6)+'°   纬度 '+lat.toFixed(6)+'°';
}
function drawMap() {
  dx=Math.max((1-z)*(x+width),Math.min(dx,(1-z)*x));
  dy=Math.max((1-z)*(y+height),Math.min(dy,(1-z)*y));
  camera.setAttribute('transform','translate('+dx+' '+dy+') scale('+z+')');
  el('zoom').textContent=z.toFixed(1)+'×';
  const px = z * width / geo.metres[0];
  const metres = [500,250,200,100,50,25,20,10,5].find(m=>m*px<=112);
  el('distance').textContent=metres+' m';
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
