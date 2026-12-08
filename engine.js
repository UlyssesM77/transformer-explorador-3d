export const COLORS=['#65e2c3','#ffb784','#a49cff','#74c7f7','#ef8fab','#e5cd79','#8bd69c','#b1c7e9','#d5a3e8','#ed9d65','#73d0d1','#b5d96e','#bca7fb','#f4aab6','#8db2e7','#d6c699'];
export const STAGES=[
 {name:'Tokenización',short:'Tokens e IDs',formula:'texto → tokens → IDs',dimension:0},
 {name:'Embedding',short:'Embedding',formula:'E[token]',dimension:48},
 {name:'Posición',short:'+ posición',formula:'X = E[token] + P[posición]',dimension:48},
 {name:'Atención · bloque 1',short:'Autoatención 1',formula:'H = X + MultiHead(LayerNorm(X))',dimension:48,block:0},
 {name:'Feed-forward · bloque 1',short:'Feed-forward 1',formula:'Y = H + FFN(LayerNorm(H))',dimension:48,block:0},
 {name:'Atención · bloque 2',short:'Autoatención 2',formula:'H = X + MultiHead(LayerNorm(X))',dimension:48,block:1},
 {name:'Feed-forward · bloque 2',short:'Feed-forward 2',formula:'Y = H + FFN(LayerNorm(H))',dimension:48,block:1},
 {name:'Normalización final',short:'LayerNorm',formula:'Z = LayerNorm(Y)',dimension:48},
 {name:'Salida',short:'Logits y softmax',formula:'p = softmax(ZW + b)',dimension:31}
];
export function tokenize(text,model){
 const clean=text.normalize('NFC'),parts=[...clean.matchAll(/[\p{L}\p{N}_]+|[^\s\p{L}\p{N}_]/gu)];
 const lookup=new Map(model.vocab.map((w,i)=>[w,i]));
 const all=parts.map((m,index)=>({text:m[0],key:m[0].toLowerCase(),id:lookup.get(m[0].toLowerCase())??model.vocab.length,index,unknown:!lookup.has(m[0].toLowerCase())}));
 return {all,tokens:all.slice(-model.context),omitted:Math.max(0,all.length-model.context)};
}
const add=(a,b)=>a.map((v,i)=>v+b[i]);
export function linear(x,w,b){return x.map(row=>w.map((wr,j)=>wr.reduce((s,v,k)=>s+v*row[k],b?.[j]??0)))}
export function norm(x,w,b,eps=1e-5){return x.map(row=>{const mean=row.reduce((a,v)=>a+v,0)/row.length;const variance=row.reduce((a,v)=>a+(v-mean)**2,0)/row.length;const den=Math.sqrt(variance+eps);return row.map((v,j)=>(v-mean)/den*w[j]+b[j])})}
export function softmax(row){const max=Math.max(...row),e=row.map(v=>Math.exp(v-max)),sum=e.reduce((a,v)=>a+v,0);return e.map(v=>v/sum)}
function erf(x){const sign=x<0?-1:1,a=Math.abs(x),t=1/(1+.3275911*a);return sign*(1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-a*a))}
function gelu(x){return .5*x*(1+erf(x/Math.sqrt(2)))}
export function forward(model,ids,{causal=true}={}){
 if(!ids.length||ids.length>model.context)throw new Error('La secuencia debe tener entre 1 y '+model.context+' tokens.');
 const W=model.weights,D=model.dimension,H=model.heads,dh=D/H;
 const E=ids.map(id=>[...(W['token_embedding.weight'][id]??model.unknown_embedding)]);
 let x=E.map((r,i)=>add(r,W['position_embedding.weight'][i]));
 const stages=[E,x],blocks=[];
 for(let layer=0;layer<model.layers;layer++){
  const prefix=`blocks.${layer}.`,n=norm(x,W[prefix+'norm1.weight'],W[prefix+'norm1.bias']);
  const qkv=linear(n,W[prefix+'attention.in_proj_weight'],W[prefix+'attention.in_proj_bias']);
  const Q=qkv.map(r=>r.slice(0,D)),K=qkv.map(r=>r.slice(D,2*D)),V=qkv.map(r=>r.slice(2*D));
  const weights=[],scores=[],heads=[];
  for(let h=0;h<H;h++){
   const off=h*dh,score=Q.map((q,i)=>K.map((k,j)=>causal&&j>i?-Infinity:q.slice(off,off+dh).reduce((s,v,c)=>s+v*k[off+c],0)/Math.sqrt(dh)));
   const a=score.map(softmax),mixed=a.map(row=>Array.from({length:dh},(_,c)=>row.reduce((s,v,j)=>s+v*V[j][off+c],0)));
   scores.push(score);weights.push(a);heads.push(mixed);
  }
  const concat=x.map((_,i)=>heads.flatMap(h=>h[i]));
  const update=linear(concat,W[prefix+'attention.out_proj.weight'],W[prefix+'attention.out_proj.bias']);
  x=x.map((r,i)=>add(r,update[i]));stages.push(x);
  const n2=norm(x,W[prefix+'norm2.weight'],W[prefix+'norm2.bias']);
  const hidden=linear(n2,W[prefix+'ffn.0.weight'],W[prefix+'ffn.0.bias']).map(r=>r.map(gelu));
  const ffn=linear(hidden,W[prefix+'ffn.2.weight'],W[prefix+'ffn.2.bias']);
  x=x.map((r,i)=>add(r,ffn[i]));stages.push(x);
  blocks.push({Q,K,V,scores,weights,update,hidden,ffn});
 }
 x=norm(x,W['norm.weight'],W['norm.bias']);stages.push(x);
 const logits=linear(x,W['lm_head.weight'],W['lm_head.bias']);stages.push(logits);
 return {stages,blocks,probabilities:logits.map(softmax)};
}
export function stageVectors(result,stage){return result.stages[Math.max(0,stage-1)]}
export function cosine(a,b){const dot=a.reduce((s,v,i)=>s+v*b[i],0),aa=Math.hypot(...a),bb=Math.hypot(...b);return aa&&bb?dot/(aa*bb):0}
