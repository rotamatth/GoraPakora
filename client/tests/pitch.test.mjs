import { contour, classify, dtwDistance, scoreAgainst, yin, targetContour } from "../dist/js/pitch.js";
const SR=16000;
function synth(shape, base=120, dur=0.5){
  const n=Math.floor(SR*dur), out=new Float32Array(n); let phase=0;
  for(let i=0;i<n;i++){
    const t=i/(n-1), pos=t*(shape.length-1), lo=Math.floor(pos), hi=Math.min(lo+1,shape.length-1);
    const st=shape[lo]+(shape[hi]-shape[lo])*(pos-lo);
    phase+=2*Math.PI*base*Math.pow(2,st/12)/SR;
    let s=0; for(let k=1;k<12;k++) s+=Math.sin(phase*k)/k;
    out[i]=s*Math.min(1,i/200)*Math.min(1,(n-i)/200);
  }
  const pk=Math.max(...out.map(Math.abs)); for(let i=0;i<n;i++) out[i]/=pk; return out;
}
const lin=(a,b,n)=>Array.from({length:n},(_,i)=>a+(b-a)*i/(n-1));
const SHAPES={
  LEVEL:new Array(20).fill(0),
  FALL:lin(3,-3,20),
  RISE:lin(-3,3,20),
  DIP_RISE:[...lin(0,-4,10),...lin(-4,3,10)],
  DIP_FROM_HIGH:[...lin(2,-3,10),...lin(-3,2.6,10)],
};
const EXPECT={LEVEL:"level",FALL:"high",RISE:"low",DIP_RISE:"low",DIP_FROM_HIGH:"low"};
let pass=0,fail=0;
const check=(n,c,x="")=>{c?(pass++,console.log(`  ok   ${n}`)):(fail++,console.log(`  FAIL ${n} ${x}`));};

for(const hz of [85,110,150,220,330]){
  const b=new Float32Array(1024); let ph=0;
  for(let i=0;i<1024;i++){ph+=2*Math.PI*hz/SR;b[i]=Math.sin(ph)+0.4*Math.sin(2*ph)+0.2*Math.sin(3*ph);}
  const g=yin(b,SR); check(`yin ${hz}Hz -> ${g.toFixed(1)}`, Math.abs(g-hz)/hz<0.02);
}
for(const base of [95,130,210]){
  for(const [name,shape] of Object.entries(SHAPES)){
    const got=classify(contour(synth(shape,base),SR).values).tone;
    check(`${name} @${base}Hz -> ${got}`, got===EXPECT[name], `expected ${EXPECT[name]}`);
  }
}
const m=contour(synth(SHAPES.FALL,110),SR).values, f=contour(synth(SHAPES.FALL,220),SR).values;
check(`sex-invariance -> ${scoreAgainst(m,f)}/100`, scoreAgainst(m,f)>=90);

// The schematic drawn as the target for a tone has to BE that tone. It is the
// only guidance a learner gets before a native recording exists, so a shape
// that the classifier reads as something else would teach the wrong mouth.
for(const tone of ["level","low","high"]){
  const got=classify(targetContour(tone)).tone;
  check(`target shape ${tone} -> ${got}`, got===tone, `expected ${tone}`);
}
// And it has to survive being spoken: synthesise the schematic, track it back.
for(const tone of ["low","high"]){
  const got=classify(contour(synth(targetContour(tone),130),SR).values).tone;
  check(`target shape ${tone} sung back -> ${got}`, got===tone, `expected ${tone}`);
}
console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail?1:0);
