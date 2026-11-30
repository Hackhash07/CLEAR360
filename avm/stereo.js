function surroundPoint(x,y) {
  const cx=Math.max(-.9,Math.min(.9,x)), cy=Math.max(-2.15,Math.min(2.15,y));
  const dx=x-cx, dy=y-cy, distance=Math.hypot(dx,dy);
  const excess=Math.max(distance-5,0), angle=Math.min(excess,Math.PI/2);
  const scale=(Math.min(distance,5)+Math.sin(angle))/Math.max(distance,1e-8);
  return [cx+dx*scale,cy+dy*scale,1-Math.cos(angle)+2.5*Math.max(excess-Math.PI/2,0)];
}
/* Sparse-grid calibrated stereo. World is vehicle right, forward, up. */
function recoverObstacleSurfaces(cameras) {
  const dot = (a,b) => a.reduce((s,v,i)=>s+v*b[i],0);
  const sub = (a,b) => a.map((v,i)=>v-b[i]);
  const unit = a => a.map(v=>v/Math.hypot(...a));
  function project(c,p) {
    const [x,y,z]=c.world_to_camera.map(r=>dot(r.slice(0,3),p)+r[3]);
    if(z<=0) return null;
    const r=Math.hypot(x,y), t=Math.atan2(r,z);
    const scale=c.model==='fisheye' ? distorted(c,t)/Math.max(r,1e-12) : 1/z;
    const [fx,fy,cx,cy]=c.K;
    const u=fx*x*scale+cx,v=fy*y*scale+cy;
    return u>=3 && v>=3 && u<c.w-4 && v<c.h-4 ? [u,v] : null;
  }
  function distorted(c,t) {
    const [a,b,d,e]=c.distortion, q=t*t;
    return t*(1+q*(a+q*(b+q*(d+q*e))));
  }
  function ray(c,u,v) {
    const [fx,fy,cx,cy]=c.K, x=(u-cx)/fx,y=(v-cy)/fy;
    let local=[x,y,1];
    if(c.model==='fisheye') {
      const rd=Math.hypot(x,y);
      let lo=0,hi=Math.PI/2;
      if(rd>distorted(c,hi)) return null;
      for(let i=0;i<16;i++){const t=(lo+hi)/2;if(distorted(c,t)<rd)lo=t;else hi=t}
      const t=(lo+hi)/2, s=Math.sin(t)/Math.max(rd,1e-12);
      local=[s*x,s*y,Math.cos(t)];
    }
    return unit(c.inverse.map(r=>dot(r,local)));
  }
  function sample(c,u,v) {
    const x=Math.floor(u),y=Math.floor(v),a=u-x,b=v-y,i=y*c.w+x;
    return (1-b)*((1-a)*c.gray[i]+a*c.gray[i+1])+b*((1-a)*c.gray[i+c.w]+a*c.gray[i+c.w+1]);
  }
  const offsets=[[-2,-2],[0,-2],[2,-2],[-2,0],[0,0],[2,0],[-2,2],[0,2],[2,2]];
  function match(c,b,u,v) {
    const rays=offsets.map(([x,y])=>ray(c,u+x,v+y));
    if(rays.some(r=>!r))return null;
    const patch=offsets.map(([x,y])=>sample(c,u+x,v+y));
    const mean=patch.reduce((s,v)=>s+v,0)/9;
    const centered=patch.map(v=>v-mean), energy=dot(centered,centered);
    if(energy<9*9*9)return null;
    const costs=[],ranges=[];
    let winner=-1,min=Infinity;
    // Sweep inverse range with small pixel motion for nearer hypotheses.
    for(let i=0;i<100;i++){
      const range=1/(1/11+i*(1/.65-1/11)/99);
      ranges.push(range);
      const values=[];
      for(const direction of rays){
        const q=project(b,c.center.map((v,k)=>v+range*direction[k]));
        if(!q)break;
        values.push(sample(b,...q));
      }
      let cost=Infinity;
      if(values.length===9){
        const m=values.reduce((s,v)=>s+v,0)/9;
        const dif=values.map(v=>v-m);
        cost=1-dot(centered,dif)/Math.sqrt(Math.max(1,energy*dot(dif,dif)));
      }
      costs.push(cost);
      if(cost<min){min=cost;winner=i}
    }
    if(winner<1 || winner>=99 || min>.16)return null;
    if(costs.some((v,j)=>Math.abs(j-winner)>3 && v<min+.09))return null;
    const l=costs[winner-1],r=costs[winner+1],den=l+r-2*min;
    const delta=Number.isFinite(den)&&den>1e-8 ? Math.max(-.5,Math.min(.5,(l-r)/(2*den))) : 0;
    const depth=1/(1/ranges[winner]+delta*(1/.65-1/11)/99);
    const point=c.center.map((v,k)=>v+depth*rays[4][k]);
    if(point[2]<.10||point[2]>4 || (Math.abs(point[0])<.92 && Math.abs(point[1])<2.16))return null;
    return point;
  }
  const patches=[];
  for(const c of cameras){
    const axis=c.world_to_camera[2].slice(0,3);
    const partners=cameras.filter(b=>b!==c && Math.hypot(...sub(b.center,c.center))>.12 &&
      dot(axis,b.world_to_camera[2].slice(0,3))>-.3).sort((a,b)=>
      Math.hypot(...sub(a.center,c.center))-Math.hypot(...sub(b.center,c.center))).slice(0,2);
    const step=5, cols=Math.floor((c.w-8)/step), rows=Math.floor((c.h-8)/step);
    const grid=new Array(cols*rows), positions=[],uv=[],indices=[];
    for(let j=0;j<rows;j++)for(let i=0;i<cols;i++){
      const u=4+i*step,v=4+j*step,direction=ray(c,u,v);
      if(!direction)continue;
      for(const b of partners){
        if(![1.5,3,6,10].some(t=>project(b,c.center.map((x,k)=>x+t*direction[k]))))continue;
        const p=match(c,b,u,v);
        if(!p)continue;
        const q=project(b,p);
        if(!q || dot(direction,unit(sub(p,b.center)))>Math.cos(2.5*Math.PI/180))continue;
        const reverse=match(b,c,...q), range=Math.hypot(...sub(p,c.center));
        if(!reverse||Math.hypot(...sub(p,reverse))>Math.max(.06,.025*range))continue;
        grid[j*cols+i]={index:positions.length/3,p,range};
        positions.push(...p);uv.push((u+.5)/c.w,1-(v+.5)/c.h);break;
      }
    }
    function triangle(a,b,d){
      if(!a||!b||!d)return;
      const span=Math.max(Math.hypot(...sub(a.p,b.p)),Math.hypot(...sub(a.p,d.p)),Math.hypot(...sub(b.p,d.p)));
      if(span<Math.min(.45,.16*Math.min(a.range,b.range,d.range)))indices.push(a.index,b.index,d.index);
    }
    for(let j=0;j<rows-1;j++)for(let i=0;i<cols-1;i++){
      const n=j*cols+i;triangle(grid[n],grid[n+cols],grid[n+1]);triangle(grid[n+1],grid[n+cols],grid[n+cols+1]);
    }
    if(indices.length)patches.push({name:c.file,positions,uv,indices});
  }
  // Rasterize recovered grid triangles in their source images. The strongest
  // observation at each bowl texel determines whether it was projected twice.
  const maps=new Map();
  for(const patch of patches){
    const c=cameras.find(cam=>cam.file===patch.name), mask=new Float32Array(c.w*c.h);
    for(let n=0;n<patch.indices.length;n+=3){
      const [a,b,d]=patch.indices.slice(n,n+3).map(k=>[Math.round(patch.uv[2*k]*c.w-.5),
        Math.round((1-patch.uv[2*k+1])*c.h-.5),Math.hypot(...sub(patch.positions.slice(3*k,3*k+3),c.center))]);
      const det=(b[1]-d[1])*(a[0]-d[0])+(d[0]-b[0])*(a[1]-d[1]);
      if(det===0)continue;
      for(let y=Math.min(a[1],b[1],d[1]);y<=Math.max(a[1],b[1],d[1]);y++)
        for(let x=Math.min(a[0],b[0],d[0]);x<=Math.max(a[0],b[0],d[0]);x++){
          const u=((b[1]-d[1])*(x-d[0])+(d[0]-b[0])*(y-d[1]))/det;
          const v=((d[1]-a[1])*(x-d[0])+(a[0]-d[0])*(y-d[1]))/det;
          if(Math.min(u,v,1-u-v)>=0)mask[y*c.w+x]=u*a[2]+v*b[2]+(1-u-v)*d[2];
        }
    }
    maps.set(c,mask);
  }
  const width=400,height=480,keep=new Uint8Array(width*height).fill(255);
  if(patches.length)for(let j=0;j<height;j++)for(let i=0;i<width;i++){
    const x=-10+20*(i+.5)/width,y=12-24*(j+.5)/height;
    const p=surroundPoint(x,y);
    let best=0;
    for(const c of cameras){
      const [ox,oy]=c.center;
      if((Math.abs(ox/.9)>Math.abs(oy/2.15)?(p[0]-ox)*Math.sign(ox):(p[1]-oy)*Math.sign(oy))<-.03)continue;
      const q=project(c,p);if(!q)continue;
      const diff=sub(p,c.center),len=Math.hypot(...diff);
      const margin=Math.min(q[0],q[1],c.w-1-q[0],c.h-1-q[1]);
      const weight=Math.min(1,margin/(24*c.w/c.size[0]))*(dot(diff,c.world_to_camera[2].slice(0,3))/len)**4;
      if(weight<=best)continue;
      best=weight;
      const range=maps.get(c)?.[Math.round(q[1])*c.w+Math.round(q[0])];
      keep[j*width+i]=range && Math.abs(range-len)>Math.max(.12,.05*range)?0:255;
    }
  }
  return {patches,keep,width,height};
}