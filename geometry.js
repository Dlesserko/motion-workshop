// Rendering only. The simulator supplies the motor angles for every frame.
(function () {
  'use strict';
  const rad = Math.PI / 180;
  const plus=(a,b)=>a.map((v,i)=>v+b[i]), mul=(a,s)=>a.map(v=>v*s);
  const sum=(u,a,v,b)=>plus(mul(u,a),mul(v,b));
  const roots=[[.052,-.079],[.103,-.042],[.111,-.013],[.104,.017],[.09,.046]];
  const length=[[.036,.028,.023],[.046,.029,.024],[.050,.032,.026],[.046,.031,.023],[.038,.023,.019]];
  globalThis.armGeometry=function(q){
    const cy=Math.cos(q[0]*rad), sy=Math.sin(q[0]*rad);
    const segments=[];
    const stick=(u,v,r,g)=>segments.push([...u,...v,r,g]);
    let tip, a=[0,0,.25], angle=0, f;
    for(let i=0;i<3;i++){
      angle+=q[1+i]*rad;
      f=[cy*Math.cos(angle),sy*Math.cos(angle),Math.sin(angle)];
      const b=plus(a,mul(f,[.34,.30,.21][i]));
      stick(a,b,[.029,.025,.021][i],i);
      a=b;
    }
    const s=[-sy,cy,0], z=[-cy*Math.sin(angle),-sy*Math.sin(angle),Math.cos(angle)];
    const c=Math.cos(q[4]*rad), sn=Math.sin(q[4]*rad);
    const side=sum(s,c,z,sn),up=sum(z,c,s,-sn);
    const knuckles=roots.map(([x,y])=>plus(a,sum(f,x,side,y)));
    for(const k of knuckles)stick(a,k,.008,3);
    for(let i=0;i<5;i++){
      let p=knuckles[i];
      const az=(q[10]*[-.40,1,.34,-.34,-1][i]+(i===0?-38:0))*rad;
      const dir=sum(f,Math.cos(az),side,Math.sin(az));
      for(let j=0;j<3;j++){
        const theta=q[5+i]*.01*(i===0?[58,116,174]:[73,151,207])[j]*rad;
        let end=plus(p,mul(sum(dir,Math.cos(theta),up,-Math.sin(theta)),length[i][j]));
        stick(p,end,[.008,.007,.0065][j],i+4);
        p=end;
      }
      if(i===1)tip=p;
    }
    return {segments,tip};
  };
})();
