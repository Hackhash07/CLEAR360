// Bake photos into the orbit viewer's existing surface coordinates, off the UI thread.
onmessage=({data:cameras})=>{
  const width=1200,height=1440,n=width*height;
  const wx=new Float32Array(n),wy=new Float32Array(n),wz=new Float32Array(n);
  for(let j=0,k=0;j<height;j++)for(let i=0;i<width;i++,k++){
    const x=-10+20*i/(width-1), y=12-24*j/(height-1);
    const cx=Math.max(-.9,Math.min(.9,x)),cy=Math.max(-2.15,Math.min(2.15,y));
    const dx=x-cx,dy=y-cy,d=Math.hypot(dx,dy),excess=Math.max(d-5,0),a=Math.min(excess,Math.PI/2);
    const scale=(Math.min(d,5)+Math.sin(a))/Math.max(d,1e-8);
    wx[k]=cx+dx*scale;wy[k]=cy+dy*scale;wz[k]=1-Math.cos(a)+2.5*Math.max(excess-Math.PI/2,0);
  }
  const weights=new Float32Array(n),rgb=new Float32Array(n*3);
  const contribution=new Float32Array(n*3), confidence=new Float32Array(n);
  for(const c of cameras){
    confidence.fill(0);
    let matched=0, oldSum=0, newSum=0;
    const [w,h]=c.size,[fx,fy,cx,cy]=c.intrinsics,[ox,oy]=c.center;
    const [a,b,d]=c.world_to_camera, lateral=Math.abs(ox/.9)>Math.abs(oy/2.15);
    const image=c.pixels, coefficients=c.distortion || [0,0,0,0];
    for(let k=0;k<n;k++){
      const x=wx[k],y=wy[k],z=wz[k];
      if((lateral?(x-ox)*Math.sign(ox):(y-oy)*Math.sign(oy))<-.03)continue;
      const X=a[0]*x+a[1]*y+a[2]*z+a[3],Y=b[0]*x+b[1]*y+b[2]*z+b[3],Z=d[0]*x+d[1]*y+d[2]*z+d[3];
      if(Z<=0)continue;
      const rr=X*X+Y*Y;
      let s=1/Z;
      if(c.model==='fisheye' && rr>1e-12){
        const radius=Math.sqrt(rr),theta=Math.atan2(radius,Z),t=theta*theta;
        s=theta*(1+t*(coefficients[0]+t*(coefficients[1]+t*(coefficients[2]+t*coefficients[3]))))/radius;
      }
      const u=fx*X*s+cx,v=fy*Y*s+cy,margin=Math.min(u,v,w-1-u,h-1-v);
      if(margin<=0)continue;
      const weight=Math.min(1,margin/24)*(Z*Z/(Z*Z+rr))**2;
      const ix=Math.floor(u),iy=Math.floor(v),p=4*(iy*w+ix),du=u-ix,dv=v-iy;
      for(let channel=0;channel<3;channel++){
        const q=p+channel;
        const top=image[q]*(1-du)+image[q+4]*du, bottom=image[q+4*w]*(1-du)+image[q+4*w+4]*du;
        const value=top*(1-dv)+bottom*dv;
        contribution[3*k+channel]=value;
        if(weight>.08 && weights[k]>.08){oldSum+=rgb[3*k+channel]/weights[k];newSum+=value}
      }
      if(weight>.08 && weights[k]>.08)matched++;
      confidence[k]=weight;
    }
    const gain=matched>100?Math.min(1.18,Math.max(.85,oldSum/Math.max(newSum,3*matched))):1;
    for(let k=0;k<n;k++){
      const weight=confidence[k];
      if(weight===0)continue;
      for(let channel=0;channel<3;channel++)rgb[3*k+channel]+=weight*gain*contribution[3*k+channel];
      weights[k]+=weight;
    }
  }
  const pixels=new Uint8ClampedArray(n*4);
  for(let k=0;k<n;k++){
    for(let c=0;c<3;c++)pixels[4*k+c]=weights[k]>1e-5?rgb[3*k+c]/weights[k]:[39,43,47][c];
    pixels[4*k+3]=255;
  }
  postMessage({pixels,width,height},[pixels.buffer]);
};
