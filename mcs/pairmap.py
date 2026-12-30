"""Shared pan and zoom for the two canvases in a full evaluation."""

import json


def paired_map(page, city, bounds, metres):
    from .atlas import svg_image

    width, height = metres
    image = svg_image(city.lower(), bounds, 0, 0, width, height)
    marker = f'<template id="base"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" preserveAspectRatio="none">{image}</svg></template>'
    return (
        page
        + marker
        + UI.replace("_BOUNDS_", json.dumps(bounds)).replace("_WIDTH_", str(width))
    )


UI = """<style>
.baseframe,.geocamera{position:relative;display:block;overflow:hidden;touch-action:none;cursor:grab}
.baseframe:active{cursor:grabbing}.geocamera{transform-origin:0 0;pointer-events:none}
.geocamera>svg{position:absolute;inset:0;width:100%;height:100%;background:#c3d1db}
.geocamera canvas{display:block;position:relative;z-index:1;border-radius:0}
.scale{position:absolute;left:9px;bottom:7px;display:block;z-index:2;color:#182c3a;background:#fff;padding:3px 6px;font-size:12px}
.scale i{display:block;height:4px;border:solid #182c3a;border-width:0 1px 2px}
#mapControls{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:1em 0;font-size:14px}
#mapControls label{display:flex;gap:4px} #mapControls a{color:inherit;font-size:12px}#cursor{font-variant-numeric:tabular-nums}
</style><div id="mapControls"><label><input type="checkbox" id="showMap" checked>底图</label>
<button id="less">−</button><button id="more">＋</button><button id="home">复位</button>
<span>同步缩放与拖动</span><span id="cursor"></span>
<a href="https://www.openstreetmap.org/copyright">OpenFreeMap · © OpenMapTiles · © OpenStreetMap contributors</a></div>
<script>
(()=>{
  const [[west,south],[east,north]]=_BOUNDS_, width=_WIDTH_, by=id=>document.getElementById(id);
  let z=1,x=0,y=0;
  function setCoord([u,v]){
    const lon=west+(east-west)*(u-x)/z, lat=north-(north-south)*(v-y)/z;
    by("cursor").textContent=z.toFixed(1)+"×  经度 "+lon.toFixed(6)+"°  纬度 "+lat.toFixed(6)+"°";
  }
  function redraw(){
    x=Math.max(1-z,Math.min(x,0));y=Math.max(1-z,Math.min(y,0));
    for(const p of document.querySelectorAll(".geocamera")){
      p.style.transform="translate("+100*x+"%,"+100*y+"%) scale("+z+")";
      p.querySelector("svg").style.visibility=by("showMap").checked?"visible":"hidden";
      const metres=[500,250,200,100,50,25,10].find(v=>v*z/width<.19);
      const scale=p.nextElementSibling;
      scale.style.width=(100*metres*z/width)+"%";
      scale.style.boxSizing="content-box";
      scale.innerHTML=metres+" m<i></i>";
    }
    setCoord([.5,.5]);
  }
  function change(level,[u,v]=[.5,.5]){
    const newZ=Math.max(1,Math.min(8,level));
    x=u-(u-x)*newZ/z;y=v-(v-y)*newZ/z;z=newZ;
    redraw();setCoord([u,v]);
  }
  for(const canvas of document.querySelectorAll("canvas")){
    const base=document.createElement("div"), group=document.createElement("div");
    canvas.replaceWith(base);base.className="baseframe";group.className="geocamera";
    base.append(group);base.insertAdjacentHTML("beforeend",'<span class="scale"></span>');
    group.append(by("base").content.cloneNode(true),canvas);
    const local=e=>{const r=base.getBoundingClientRect();return [(e.clientX-r.x)/r.width,(e.clientY-r.y)/r.height]};
    let prev=null;
    base.onwheel=e=>{e.preventDefault();change(z*Math.exp(-e.deltaY*.0015),local(e))};
    base.onpointerdown=e=>{if(e.isPrimary){base.setPointerCapture(e.pointerId);prev=local(e)}};
    base.onpointermove=e=>{
      if(!e.isPrimary)return;
      const pt=local(e);
      if(prev){x+=pt[0]-prev[0];y+=pt[1]-prev[1];prev=pt;redraw()}
      if(pt.every(k=>k>=0&&k<=1))setCoord(pt);
    };
    base.onpointerup=base.onpointercancel=base.onlostpointercapture=()=>{prev=null};
  }
  by("showMap").onchange=redraw;
  by("home").onclick=()=>change(1);
  by("more").onclick=()=>change(z*1.5);
  by("less").onclick=()=>change(z/1.5);
  redraw();
})();
</script>"""
