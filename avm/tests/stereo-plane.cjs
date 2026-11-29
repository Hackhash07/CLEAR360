const {readFileSync}=require('node:fs');
const {join}=require('node:path');
const source=readFileSync(join(__dirname,'../stereo.js'),'utf8');
function validate(recover) {
  function rig(range, texture, model) {
    return [-.4,.4].map((x,i)=>{
      const w=96,h=70,f=68,cx=48,cy=35, gray=new Uint8Array(w*h);
      for(let v=0;v<h;v++)for(let u=0;u<w;u++){
        const nx=(u-cx)/f,ny=(v-cy)/f,r=Math.hypot(nx,ny);
        const s=model==='fisheye' && r>0?Math.tan(r)/r:1;
        const X=x+range*nx*s,Z=1-range*ny*s;
        gray[v*w+u]=texture?125+43*Math.sin(15*X+4*Z)+35*Math.sin(17*Z-2*X)+36*Math.sin(14*X*Z):100;
      }
      return {file:String(i),model,distortion:[0,0,0,0],w,h,size:[w,h],K:[f,f,cx,cy],center:[x,2,1],
        world_to_camera:[[1,0,0,-x],[0,0,-1,1],[0,1,0,-2]],inverse:[[1,0,0],[0,0,1],[0,-1,0]],gray};
    });
  }
  const report=[];
  for(const model of ['pinhole','fisheye']){
    const {patches,keep}=recover(rig(4,true,model));
    const errors=patches.flatMap(p=>p.indices.map(i=>Math.abs(p.positions[3*i+1]-6))).sort((a,b)=>a-b);
    const p95=errors[Math.floor(.95*errors.length)];
    if(errors.length<90||p95>.12||!keep.some(v=>v===0))throw Error('Stereo plane regression: '+model);
    report.push({model,triangles:errors.length/3,median:errors[errors.length>>1],p95});
  }
  if(recover(rig(4,false,'pinhole')).patches.length)throw Error('Invented textureless geometry');
  const mono=rig(4,true,'pinhole')[0];
  if(recover([mono,{...mono,file:'duplicate'}]).patches.length)throw Error('Zero-baseline depth');
  return report;
}
console.table(validate(new Function(source+';return recoverObstacleSurfaces')()));
