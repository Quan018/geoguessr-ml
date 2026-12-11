const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');
const core = require('../../companion/core.js');

// A synthetic document exercises the controller state machine without opening
// a browser, a game account, imagery, or a trained model.
function controller({ finished = false, finishOnSubmit = false, emptyMapLabel = false, nextLabel = null, finishKind = 'openguessr' } = {}) {
  const state = { predictions: 0, placements: 0, replays: 0, continuations: 0, submissions: 0, finished };
  class Node {
    constructor(text = '', x = 0) {
      this.innerText = text; this.textContent = ''; this.children = [];
      this.style = {}; this.hidden = false; this.checked = false;
      this.isConnected = true; this.x = x;
    }
    getBoundingClientRect() { return { x:this.x, y:700, width:80, height:40, right:this.x+80, bottom:740, top:700, left:this.x }; }
    getAttribute() { return null; }
    replaceChildren(...nodes) { this.children = nodes; }
    append(node) { this.children.push(node); }
    get childElementCount() { return this.children.length; }
    click() { this.onclick?.(); }
    remove() {}
  }
  const ids = Object.fromEntries(['status','guesses','first','previews','view-details','predict','one','compare','start','stop','close','export','advance','multi'].map(id => [id,new Node()]));
  const shadow = { getElementById:id=>ids[id] };
  const host = new Node(); host.attachShadow=()=>shadow;
  const scene = new Node(); scene.getBoundingClientRect=()=>({x:0,y:0,width:1000,height:800,left:0,top:0,right:1000,bottom:800});
  const guess = new Node('Guess',800), replay=new Node('Play again',600), leave=new Node('Leave',700);
  if(emptyMapLabel){guess.innerText='PLACE YOUR PIN ON THE MAP';guess.disabled=true;}
  guess.onclick=()=>{state.submissions++; if(finishOnSubmit)state.finished=true;};
  replay.onclick=()=>state.replays++;
  leave.onclick=()=>state.continuations++;
  const next=new Node(nextLabel || '',500);
  if(finishKind==='geoguessr'){replay.innerText='GAME SUMMARY';leave.innerText='CONTINUE';}
  const buttons=()=>state.finished?[replay,leave]:nextLabel?[guess,next]:[guess];
  const document={
    visibilityState:'visible', documentElement:{append(){}},
    getElementById:()=>null,
    createElement:tag=>tag==='div'?host:new Node(),
    querySelectorAll:selector=>selector==='iframe'?[scene]:selector.startsWith('button,')?buttons():[],
    elementFromPoint:(x,y)=>buttons().find(n=>x>=n.x&&x<=n.x+80),
  };
  const context=vm.createContext({
    document,location:{hostname:'openguessr.com',pathname:'/'},innerWidth:1000,innerHeight:800,
    GeoMlCore:core,Date,Blob,URL,console,
    getComputedStyle:()=>({visibility:'visible',display:'block'}),
    setTimeout:(fn)=>{queueMicrotask(fn);return 1;},
    requestAnimationFrame:fn=>queueMicrotask(fn),
    chrome:{runtime:{onMessage:{addListener(){}},async sendMessage(message){
      if(message.type==='map-info')return {ok:true,value:{rect:{x:900,y:600,width:100,height:100}}};
      if(message.type==='predict'){
        state.predictions++;
        if(state.pending)await state.pending;
        return {ok:true,value:{id:'fixture',view_count:1,model_id:'fixture',predictions:[{code:'US',country:'United States',probability:.8}],image_sha256:['image-'+state.predictions],view_previews:['data:image/jpeg;base64,fixture']}};
      }
      if(message.type==='place'){state.placements++;if(emptyMapLabel){guess.innerText='GUESS';guess.disabled=false;}return {ok:true,value:{}};}
      return {ok:true,value:{}};
    }}},
  });
  vm.runInContext(fs.readFileSync(require.resolve('../../companion/content.js'),'utf8'),context);
  return {state,ids,context};
}

test('a completed shared game stops a bounded run without starting a rematch',async()=>{
  const c=controller({finishOnSubmit:true});
  c.ids.advance.checked=true;
  await c.ids.start.onclick();
  assert.equal(c.state.submissions,1);
  assert.equal(c.state.predictions,1);
  assert.equal(c.state.placements,1);
  assert.equal(c.state.replays,0);
  assert.equal(c.ids.status.textContent,'Game finished. Start a new game when ready.');
});

test('starting on a final scoreboard sends no capture or map input',async()=>{
  const c=controller({finished:true});
  await c.ids.start.onclick();
  assert.equal(c.state.predictions,0);
  assert.equal(c.state.placements,0);
  assert.equal(c.state.replays,0);
  assert.match(c.ids.status.textContent,/Game finished/);
});

test('a new capture clears earlier answers and Stop prevents late output',async()=>{
  const c=controller();
  await c.ids.predict.onclick();
  assert.equal(c.ids.guesses.children.length,1);
  c.state.pending=new Promise(resolve=>c.state.release=resolve);
  const pending=c.ids.predict.onclick();
  for(let i=0;i<30&&c.state.predictions<2;i++)await Promise.resolve();
  assert.equal(c.state.predictions,2);
  assert.equal(c.ids.guesses.children.length,0);
  assert.equal(c.ids['view-details'].hidden,true);
  c.ids.stop.onclick();c.state.release();await pending;
  assert.equal(c.ids.status.textContent,'Stopped.');
  assert.equal(c.ids.guesses.children.length,0);
  assert.equal(c.state.placements,0);
});

test('GeoGuessr empty-map prompt allows capture but only Guess submits after placement',async()=>{
  const c=controller({emptyMapLabel:true,finishOnSubmit:true});
  await c.ids.one.onclick();
  assert.equal(c.state.predictions,1);
  assert.equal(c.state.placements,1);
  assert.equal(c.state.submissions,1);
  assert.equal(c.ids.status.textContent,'Game transition observed.');
});

test('GeoGuessr next-round screen blocks capture even with a lingering Guess control',async()=>{
  const c=controller({nextLabel:'START NEXT ROUND'});
  await c.ids.one.onclick();
  assert.equal(c.state.predictions,0);
  assert.equal(c.state.placements,0);
  assert.equal(c.state.submissions,0);
  assert.match(c.ids.status.textContent,/street round/);
});

for (const finished of [false, true]) {
  test(`GeoGuessr final podium stops without continuing (already finished: ${finished})`,async()=>{
    const c=controller({finished,finishOnSubmit:true,finishKind:'geoguessr'});
    c.ids.advance.checked=true;
    await c.ids.start.onclick();
    assert.equal(c.state.predictions,finished?0:1);
    assert.equal(c.state.submissions,finished?0:1);
    assert.equal(c.state.replays,0);
    assert.equal(c.state.continuations,0);
    assert.match(c.ids.status.textContent,/Game finished/);
  });
}

test('Continue alone does not classify an active round as a final podium',async()=>{
  const c=controller({nextLabel:'CONTINUE'});
  await c.ids.one.onclick();
  assert.match(c.ids.status.textContent,/street round/);
  assert.equal(c.state.predictions,0);
});
