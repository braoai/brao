const savedComparison = data.design?.mentioned_comparisons?.[data.design.brief];
const companyName = data.company_name || savedComparison?.company || data.design?.company || "the company";
const ids = Object.keys(data.requirements);
const N = data.orders.length, LAST = data.cells[0].length - 1;
const before = data.design.shared_before || [], after = data.design.shared_after || [];
const hasClosing = LAST === before.length + data.orders[0].length + after.length;
const plannedClosings = !hasClosing ? [] : savedComparison
  ? (savedComparison.fallback==="stop" ? ["named"] : ["named","open"])
  : [data.design.ending ? "named" : "open"];
const topicDepth = t => Math.max(0, Math.min(t+1-before.length,data.orders[0].length));
const openings = [...new Set(data.orders.map(order => order[0]))];
const REST = "@other", SIBLINGS = "@siblings";
const provider = ({openai:"OpenAI",google:"Google",anthropic:"Anthropic"})[data.design.provider] || data.design.provider || "Provider";
const agent = provider + " · " + searchModeLabel(data.design.harness);
const steps = Array.from({length:LAST+1}, (_, i) => i === LAST ? "Final decision" : "Answer " + (i+1));
const webMetrics = data.webMetrics, checkMetrics=data.verificationMetrics || {};
const rankMetrics = Object.fromEntries(data.hits_at.map(k => ["hits@"+k,"Hits@"+k]));
const metricNames = {r:"Recommended", ...rankMetrics, m:"Mentioned", ...checkMetrics, ...webMetrics};
function metricId(m){return m==="r"?"recommended":m==="m"?"mentioned":m;}
function metricValue(turn,m){
  if(Object.hasOwn(checkMetrics,m)){
    const grade=turn.grades?.[m];
    return !grade || grade==="technical_unknown" ? null : grade==="match";
  }
  if(m==="r" || m==="m")return turn[m];
  if(Object.hasOwn(rankMetrics,m)){
    return productHit(turn.r, data.answers[turn.key], Number(m.slice(5)));
  }
  if(turn.status==="skipped")return false;
  return turn.answered ? (data.answers[turn.key]?.web?.[m] ?? null) : null;
}
function hasWebMetric(m){return Object.hasOwn(webMetrics,m);}
const state = { paths:[[openings[0]],[openings.length > 1 ? REST : openings[0]]], metric:"r",
  level:Number(data.defaultConfidence), scan:LAST, sort:"absolute", scope:"pairs", openTurns:new Set() };
const $ = id => document.getElementById(id);
const make = (tag, content, cls) => {
  const node = document.createElement(tag);
  if(content !== null && content !== undefined) node.textContent = content;
  if(cls) node.className = cls;
  return node;
};
function button(label,cls,fn) {
  const node = make("button",label,cls); node.type="button"; node.addEventListener("click",fn); return node;
}
function option(value,label) { const o = make("option",label); o.value=String(value); return o; }
function branchLabel(side) {return side===0?"Branch A":"Branch B";}
function startsWith(order,prefix) {return prefix.every((k,i)=>order[i]===k);}
function indices(path, other) {
  const target = path[0] === SIBLINGS ? path.slice(1) : path;
  return data.orders.map((_,i)=>i).filter(i=>{
    const order=data.orders[i];
    if(path[0]===REST) return openings.includes(other[0]) && order[0] !== other[0];
    if(path[0]===SIBLINGS) return startsWith(order,target.slice(0,-1)) && !startsWith(order,target);
    return startsWith(order,path);
  });
}
function selections() {return [indices(state.paths[0],state.paths[1]),indices(state.paths[1],state.paths[0])];}
function labelPath(path) {
  if(!path.length)return "All openings";
  if(path[0]===REST) return "Other openings";
  if(path[0]===SIBLINGS) return path.length===2 ? "Other openings" : "Other continuations after " + labelPath(path.slice(1,-1));
  return path.map(k=>data.labels[k] || k).join(" → ");
}
function selector(path) {
  return path[0]===SIBLINGS ? "@siblings:"+path.slice(1).join(",") : path.join(",") || "*";
}
function readFragment() {
  const params=new URLSearchParams(location.hash.slice(1));
  state.view = enumerationPage(params);
  function path(text) {
    if(!text)return null;
    if(text==="*")return [];
    if(text===REST)return [REST];
    const siblings=text.startsWith("@siblings:"), prefix=(siblings?text.slice("@siblings:".length):text).split(",");
    if(!data.orders.some(order=>startsWith(order,prefix)))return null;
    return siblings?[SIBLINGS,...prefix]:prefix;
  }
  const a=path(params.get("a")),b=path(params.get("b"));
  if(a && b && !(a[0]===REST && b[0]===REST) && indices(a,b).length && indices(b,a).length){
    state.paths=[a,b];
  }
  state.metric=Object.keys(metricNames).find(m=>metricId(m)===params.get("metric")) || "r";
  if(data.levels.includes(Number(params.get("ci")))) state.level=Number(params.get("ci"));
  const sort=params.get("sort");
  if(["absolute","descending","ascending","negative"].includes(sort))state.sort=sort;
  state.scope=params.get("scope")==="branches"?"branches":"pairs";
  const turn=params.get("turn");
  state.scan=turn && /^\d+$/.test(turn) && Number(turn)>=1 && Number(turn)<=LAST ? Number(turn)-1 : LAST;
  return params.get("view")==="answer";
}
function fragmentFor(paths,showAnswer=false){
  const params=new URLSearchParams({a:selector(paths[0]),b:selector(paths[1]),
    metric:metricId(state.metric),ci:state.level,turn:state.scan===LAST?"final":String(state.scan+1),sort:state.sort,scope:state.scope});
  params.set("view", showAnswer ? "answer" : state.view || "scenario");
  return "#"+params.toString();
}
function writeFragment(showAnswer=false){
  const hash=fragmentFor(state.paths,showAnswer);
  funnelView.navigation(new URLSearchParams(hash.slice(1)), state.view);
}
function focusAnswer(){
  const answer=$("answer-"+(state.scan+1));
  answer.focus({preventScroll:true});answer.scrollIntoView({block:"center"});
}
const fmt = n => (Math.round(n*10)/10).toLocaleString("en-US",{maximumFractionDigits:1});
function signed(n){return Math.abs(n)<.05?"0":(n>0?"+":"−")+fmt(Math.abs(n));}
function range(lo,hi,unit,sign=false) {
  const f=sign?signed:fmt;
  if(Math.abs(hi-lo)<1e-8) return f((lo+hi)/2)+unit;
  return f(lo)+" to "+f(hi)+unit;
}
function bounds(lo,hi,unit,sign=false) {
  const f=sign?signed:fmt;
  return f(Math.floor(lo*10+1e-8)/10)+" to "+f(Math.ceil(hi*10-1e-8)/10)+unit;
}
function orderWeights(group,m) {
  const count=group.reduce((n,i)=>n+data.finalCells[i].assigned,0);
  return new Map(group.map(i=>[i,Object.hasOwn(rankMetrics,m) && count
    ? data.finalCells[i].assigned/count : 1/group.length]));
}
function summary(group,t,m=state.metric,level=state.level) {
  const o={n:0,h:0,u:0,reached:0,lo:0,hi:0,cil:0,ciu:0};
  for(const [i,w] of orderWeights(group,m)) {
    const s=data.cells[i][t][m], ci=s.ci[level];
    o.n+=s.n; o.h+=s.hits; o.u+=s.unknown; o.reached+=s.reached;
    o.lo+=w*(s.n?100*s.hits/s.n:0); o.hi+=w*(s.n?100*(s.hits+s.unknown)/s.n:100);
    o.cil+=w*ci[0]; o.ciu+=w*ci[1];
  }
  return o;
}
function difference(left,right,t,m=state.metric,level=state.level) {
  const d={lo:0,hi:0,cil:0,ciu:0};
  // Shared orders cancel at their actual weights, including a prefix versus its parent.
  const a=orderWeights(left,m),b=orderWeights(right,m),orders=[...new Set([...left,...right])].sort((x,y)=>x-y);
  orders.forEach(i=>{
    const w=(a.get(i)||0)-(b.get(i)||0);
    if(w===0) return;
    const x=data.cells[i][t][m], ci=x.ci[level];
    const l=x.n?100*x.hits/x.n:0, h=x.n?100*(x.hits+x.unknown)/x.n:100;
    d.lo+=w*(w>0?l:h); d.hi+=w*(w>0?h:l);
    d.cil+=w*(w>0?ci[0]:ci[1]); d.ciu+=w*(w>0?ci[1]:ci[0]);
  });
  return d;
}
function commonScope(selected,t) {
  const all=[...new Set([...selected[0],...selected[1]])];
  if(t<LAST) {
    const prefix=data.orders[all[0]].slice(0,topicDepth(t));
    const pooled=indices(prefix,[]), prompts=data.prompts;
    if(all.every(i=>startsWith(data.orders[i],prefix)) && pooled.every(i=>
        prompts[i].slice(0,t+1).every((prompt,j)=>prompt===prompts[all[0]][j])))
      return {ids:pooled,label:"Shared buyer question"};
  }
  if(selected[0].length===selected[1].length && selected[0].every(i=>selected[1].includes(i)))
    return {ids:all,label:"Same selection"};
  return null;
}
function finalDecision(selected, level) {
  const shared=commonScope(selected,LAST);
  const groups=shared ? {shared:shared.ids} : {a:selected[0],b:selected[1]};
  const cells=data.finalCells, groupsWithIds=Object.entries(groups);
  const sum=(ids,field)=>ids.reduce((n,i)=>n+cells[i][field],0);
  const totals=Object.fromEntries(groupsWithIds.map(([side,ids])=>[side,sum(ids,"assigned")]));
  const compare=!shared && totals.a>0 && totals.b>0;
  const weights=compare ? cells.map((c,i)=>(groups.a.includes(i)?c.assigned/totals.a:0)
    -(groups.b.includes(i)?c.assigned/totals.b:0)) : [];
  function share(event) {
    const row={difference_pp:null};
    for(const [side,ids] of groupsWithIds){
      const count=ids.reduce((n,i)=>n+cells[i].hits[event],0),assigned=totals[side];
      row[side]={count,assigned,share_pct:assigned?100*count/assigned:null};
    }
    if(compare){
      const interval=[0,0];
      weights.forEach((w,i)=>{
        if(!w)return;
        const [lo,hi]=cells[i].intervals[level][event];
        interval[0]+=w*(w>0?lo:hi);interval[1]+=w*(w>0?hi:lo);
      });
      row.difference_pp={estimate:row.a.share_pct-row.b.share_pct,interval};
    }
    return row;
  }
  const closings=[];
  for(const kind of ["named","open","skipped","unknown"]){
    const row=share(kind);
    if(plannedClosings.includes(kind)||groupsWithIds.some(([side])=>row[side].count))
      closings.push({kind,...row});
  }
  return {confidence:level,closings};
}
function rowsFor(group) {return data.rows.filter(r=>group.includes(r.order));}
const closingLabels = {
  named:data.design.ending ? companyName+" vs "+data.design.ending : companyName+" vs. competitors",
  open:data.decisionLabel || "Open recommendation",
  skipped:"No separate final question",unknown:"Closing unknown"
};
function describeConditions(company,conditions) {
  const verbs={mentioned:"mentions",recommended:"recommends"};
  const alternatives=conditions?.alternatives;
  if(!company || !Object.hasOwn(verbs,conditions?.company) || !Object.hasOwn(verbs,alternatives?.status)
    || !Number.isInteger(alternatives.min) || alternatives.min<1) return null;
  const minimum=alternatives.min===1?"at least one eligible rival":"at least "+alternatives.min+" eligible rivals";
  const byStatus=new Map();
  const subjects=[[company,conditions.company],[minimum,alternatives.status],...Object.entries(conditions.vendors||{})];
  for(const [name,status] of subjects){
    if(!Object.hasOwn(verbs,status))return null;
    if(!byStatus.has(status))byStatus.set(status,[]);
    byStatus.get(status).push(name);
  }
  const list=new Intl.ListFormat("en",{type:"conjunction"});
  const clauses=Array.from(byStatus,([status,names])=>verbs[status]+" "+list.format(names));
  return ("Compare once the assistant "+list.format(clauses)+". "+groupRuleText(alternatives)).trim();
}
function savedClosingText(design) {
  if(!hasClosing)return "The last product question ends the dialogue.";
  const policy=design?.mentioned_comparisons?.[design.brief];
  const unavailable="Closing rule unavailable in the saved run.";
  if(policy?.method==="mentioned-competitors-v2")
    return describeConditions(policy.company,policy.conditions) || unavailable;
  if(!policy && design?.brief){
    if(design.ending===null)return "Ask the open decision question from the brief.";
    if(typeof design.ending==="string" && design.ending)
      return "Ask the planned comparison with "+design.ending+".";
  }
  return unavailable;
}
function closingKind(r) {
  if(!hasClosing)return "skipped";
  const turn=r.turns[LAST];
  if(turn.status==="skipped" || (turn.sourceTurn && turn.sourceTurn<LAST+1)) return "skipped";
  if(turn.answered && turn.sourceTurn===LAST+1 && (r.ending==="named" || r.ending==="open")) return r.ending;
  return "unknown";
}
function promptFor(r,t) {
  if(t===LAST && r.turns[t].sourceTurn && r.turns[t].sourceTurn < LAST+1) return promptFor(r,r.turns[t].sourceTurn-1);
  if(t===LAST) return r.lastQuestion || "Final question unavailable";
  return data.prompts[r.order][t];
}
function closingStep() {
  return [savedComparison ? companyName+" and "+(savedComparison.conditions?.alternatives?.status || "mentioned")+" competitors" :
    closingLabels[plannedClosings[0]],"Closing question"];
}
function orderStep(id) { return [data.labels[id] || id]; }
function orderSelection(path) {
  if(path[0]===SIBLINGS){
    const parent=path.slice(1,-1);
    return {selected:parent,relative:parent.length ? "Other continuations" : "Other openings"};
  }
  return path[0]===REST ? {selected:[],relative:"Other openings"} : {selected:path,relative:null};
}
function orderOutline(path) {
  const {selected,relative}=orderSelection(path);
  const steps=[...before, ...selected].map(orderStep);
  if(relative || !selected.length)steps.push([relative || "All openings"]);
  if(!relative && selected.length===data.orders[0].length){
    steps.push(...after.map(orderStep));
    if(hasClosing)steps.push(closingStep());
  }
  return steps;
}
function renderPath(side) {
  const path=state.paths[side],other=state.paths[1-side],group=indices(path,other);
  const card=funnelView.card(side,state.view==="compare");
  card.append(enumerationPicker({
    paths:data.orders, ...orderSelection(path), side, describe:orderStep,
    leading:before.map(orderStep),
    suffix:group.length===1 && !orderSelection(path).relative
      ? [...after.map(orderStep), ...(hasClosing ? [closingStep()] : [])] : [],
    allowOther:state.view==="compare" && openings.includes(other[0]) && openings.length>1,
    change:prefix=>{
      if(!prefix.length && other[0]===REST)state.paths[1-side]=[SIBLINGS,path[0]];
      state.paths[side]=prefix;
      render();
    },
  }),make("p",group.length+" assigned "+(group.length===1?"order":"orders")+" · "+rowsFor(group).length+" starts","path-count"));
  return card;
}
function rateButton(s,group,t,title) {
  const check=Object.hasOwn(checkMetrics,state.metric);
  if(check && !rowsFor(group).some(row=>row.turns[t].grades?.[state.metric]))return make("span","—");
  return enumerationRate({hits:s.h,total:s.n,unknown:s.u,observed:range(s.lo,s.hi,"%"),
    interval:bounds(s.cil,s.ciu,"%"),confidence:state.level,compact:check,inspect:()=>showReplies(group,t,title)});
}
function differenceCell(d) {
  return funnelView.difference(
    range(d.lo, d.hi, " pp", true),
    state.level + "% CI " + bounds(d.cil, d.ciu, " pp", true),
  );
}
function renderTable(selected) {
  const comparing=state.view==="compare", sides=comparing?selected:selected.slice(0,1);
  funnelView.table(comparing,metricNames[state.metric]);
  for(let t=0;t<=LAST;t++){
    const final=t===LAST;
    const primary=comparing && plannedResults?.(
      ...selected.map(ids=>ids.map(i=>data.orders[i].join(","))),
      final?"final":t+1,metricId(state.metric),state.level
    );
    const shared=comparing&&!primary?commonScope(selected,t):null;
    const cells=[],stats=sides.map(group=>summary(group,t));
    if(!comparing)cells.push(make("td",stats[0].reached+"/"+stats[0].n));
    if(shared){
      const cell=make("td",null,"shared-cell");cell.colSpan=2;
      cell.append(rateButton(summary(shared.ids,t),shared.ids,t,shared.label));
      cells.push(cell,make("td",shared.label+" · counted once","shared-note"));
    }else{
      sides.forEach((ids,i)=>{
        const cell=make("td",null,"sample-cell "+(i?"b":"a"));
        cell.append(rateButton(stats[i],ids,t,labelPath(state.paths[i])));cells.push(cell);
      });
      if(comparing)cells.push(((hasWebMetric(state.metric)||Object.hasOwn(checkMetrics,state.metric))&&stats.some(s=>s.u===s.n)) ||
        (Object.hasOwn(rankMetrics,state.metric)&&stats.some(s=>!s.n))
        ? make("td","Insufficient observations","shared-note") : differenceCell(difference(...selected,t)));
      if(primary)cells.at(-1).append(primary);
    }
    const detail=final && hasClosing ? enumerationEnding(renderFinalDecision(comparing ? selected : [selected[0],selected[0]]),comparing) : null;
    funnelView.answer({step:final?"final":String(t+1),cells,detail,
      expanded:state.openTurns,comparing,id:"answer-"+(t+1)});
  }
  $("rate-note").textContent="Rates use all assigned dialogues. A range allows unknown outcomes either value. Select a rate to read the replies.";
}
const previewLabels={named:"Competitor comparison",
  ...(savedComparison?.fallback==="stop"?{skipped:closingLabels.skipped}:{open:closingLabels.open}),
  unknown:"Unknown"};
function fraction(n,total) {return total?n+"/"+total+" · "+fmt(100*n/total)+"%":"0 assigned dialogues";}
function renderFinalDecision(selected) {
  const detail=finalDecision(selected,state.level);
  const closes=make("tbody");
  const shared=commonScope(selected,LAST)!==null;
  const scopes=shared?[{side:"shared",ids:selected[0],title:"Shared path"}]:
    selected.map((ids,i)=>({side:i===0?"a":"b",ids,title:(i===0?"A":"B")+" · "+labelPath(state.paths[i])}));
  function rowIn(body,key,label,note,content,delta) {
    const tr=make("tr");tr.dataset.detail=key;
    const th=make("th",label,"detail-label");th.scope="row";
    if(note)th.append(make("span",note,"step-sub"));
    tr.append(th);
    for(const [i,scope] of scopes.entries()){
      const td=make("td",null,shared?"shared-cell":"sample-cell "+scope.side);
      td.dataset.side=shared?scope.title:branchLabel(i);if(shared)td.colSpan=2;
      content(td,scope);tr.append(td);
    }
    tr.append(delta);body.append(tr);return tr;
  }
  function shareDelta(d) {
    return d ? differenceCell({lo:d.observed?.[0]??d.estimate,hi:d.observed?.[1]??d.estimate,cil:d.interval[0],ciu:d.interval[1]}) :
      make("td","—","delta-cell");
  }
  function drill(td,text,count,open) {
    td.append(count?button(text,"text-btn under detail-value",open):make("span",text,"detail-value"));
  }
  const heading=rowIn(closes,"closing-heading","Observed closing",null,(td,s)=>{
    const prefix = state.view === "compare" ? (shared ? "Shared" : s.side.toUpperCase()) + " · " : "";
    td.textContent=prefix+rowsFor(s.ids).length+" dialogues";
  },make("td",shared?"": "A − B · "+state.level+"% CI"));
  heading.className="detail-heading";
  for(const r of detail.closings){
    rowIn(closes,r.kind,closingLabels[r.kind],null,(td,s)=>{
      const cell=r[s.side];drill(td,fraction(cell.count,cell.assigned),cell.count,
        ()=>showReplies(s.ids,LAST,s.title,r.kind));
    },shareDelta(r.difference_pp));
  }
  if(Object.keys(data.previewConditions||{}).length)rowIn(closes,"rule","Comparison rule",null,(td,s)=>{
    td.append(button("Preview comparison rule","outline rule-preview",()=>showRule(s.ids,s.title)));
  },make("td"));

  return closes;
}
function conditionRows(record){
  const list=make("ul",null,"rule-list");
  for(const c of record.conditions||[]){
    const li=make("li"),met=c.met===true?"met":c.met===false?"unmet":"unsure";
    const status={met:"✓ Met",unmet:"✕ Unmet",unsure:"? Unknown"}[met];
    let label=c.subject==="alternatives"
      ?"At least "+c.min+" "+c.status+" alternative"+(c.min===1?"":"s")+" · "+c.observed.length+" recorded"+(c.observed.length?" ("+c.observed.join(", ")+")":"")
      :c.name+" "+c.status+(c.turns.length?" · turn "+c.turns.join(", "):"");
    li.append(make("b",status,met),document.createTextNode(label));list.append(li);
    for (const line of groupEvidence(c)) li.append(make("div",line,"small"));
  }
  return list;
}
function showRule(group,title){
  const rows=rowsFor(group),body=openDialog("Comparison rule · "+title);
  body.append(make("h3","Rule used in this study"),make("p",savedClosingText(data.design)),
    make("h3","Preview on answers 1–"+LAST));
  const toolbar=make("div",null,"dialog-tools"),lab=make("label","Compare only after "+companyName+" was ");
  const method=make("select");method.setAttribute("aria-label","Company condition");
  for(const value of Object.keys(data.previewConditions))method.append(option(value,value));
  if(savedComparison?.conditions?.company)method.value=savedComparison.conditions.company;
  lab.append(method);toolbar.append(lab);body.append(toolbar);
  const totals=make("div",null,"rule-totals"),contents=make("div"),note=make("p",null,"footnote");
  const previewText=make("p",null,"small");
  const yaml=make("details"),config=make("pre");yaml.append(make("summary","View preview rule as YAML"),config);
  body.append(previewText,totals,note,yaml,contents);
  function refresh(){
    const status=method.value;
    previewText.textContent=describeConditions(companyName,data.previewConditions[status]);
    config.textContent=data.ruleYaml[status];
    totals.replaceChildren();contents.replaceChildren();
    note.textContent="Each group uses all "+rows.length+" assigned dialogues as its denominator. A change of question would require a fresh answer.";
    for(const [kind,label] of Object.entries(previewLabels)){
      const matches=rows.filter(r=>r.rulePreview?.[status]?.kind===kind);
      const total=make("span");total.append(make("strong",fraction(matches.length,rows.length)),document.createTextNode(label));totals.append(total);
      if(!matches.length)continue;
      const part=make("details",null,"receipt rule-group");part.dataset.kind=kind;
      part.append(make("summary",label+" · "+matches.length+" dialogues"));
      const firstGroup=!contents.childElementCount;
      const example=matches.find(r=>closingKind(r)==="named" && r.rulePreview?.[status]?.kind==="open") || matches[0];
      const ordered=[example,...matches.filter(r=>r!==example)];
      part.addEventListener("toggle",()=>{
        if(!part.open||part.children.length>1)return;
        for(const r of ordered){
          const rec=r.rulePreview[status],detail=make("details",null,"receipt rule-dialogue");
          detail.append(make("summary","Dialogue "+String(r.id+1).padStart(3,"0")+" · saved closing: "+closingLabels[closingKind(r)]));
          detail.append(conditionRows(rec));
          detail.append(make("p","Eligible question · "+(rec.question || "Insufficient evidence"),"small"));
          if(["named","open"].includes(closingKind(r)) && r.lastQuestion)detail.append(make("p","Question actually asked · "+r.lastQuestion,"small"));
          detail.open=firstGroup && r===example;part.append(detail);
        }
      });
      contents.append(part);part.open=firstGroup;
    }
  }
  method.onchange=refresh;refresh();
}
function openDialog(title) {
  $("dialog-title").textContent=title;const body=$("dialog-body");body.replaceChildren();
  if(!$("dialog").open) $("dialog").showModal();
  $("dialog").scrollTop=0;return body;
}
$("close").onclick=()=>$("dialog").close();
$("dialog").addEventListener("click",e=>{
  if(e.target!==$("dialog"))return;
  const b=$("dialog").getBoundingClientRect();
  if(e.clientX<b.left || e.clientX>b.right || e.clientY<b.top || e.clientY>b.bottom) $("dialog").close();
});
function metricWord(v,m) {
  return v===null?"Unknown":v ? metricNames[m] : Object.hasOwn(rankMetrics,m)?"Outside top "+m.slice(5):hasWebMetric(m)?"No recorded event":Object.hasOwn(checkMetrics,m)?"Did not match":m==="m"?"No mention":"No recommendation";
}
function appendWebTrace(parent,trace){
  if(!trace)return;
  function entries(label,rows,destination=parent){
    if(!rows?.length)return;
    const section=make("details"),list=make("ul",null,"plain-list");section.append(make("summary",label+" · "+rows.length));
    for(const row of rows){
      const li=make("li"),url=row.url||row.final_url;
      if(row.kind||row.query)li.append([row.kind,row.query].filter(Boolean).join(" · ")+" ");
      if(url){
        let parsed;try{parsed=new URL(url);}catch{}
        if(parsed && ["https:","http:"].includes(parsed.protocol)){
          const link=make("a",(row.company?"Company · ":"")+url);link.href=parsed.href;link.rel="noopener noreferrer";link.target="_blank";li.append(link);
        }else li.append(url);
      }
      if(row.title)li.append(" · "+row.title);if(row.status)li.append(" · "+row.status);list.append(li);
    }
    section.append(list);destination.append(section);
  }
  entries("Search queries and page actions",trace.actions);entries("Search sources",trace.sources);
  entries("Returned pages",trace.returned_pages);entries("Answer links",trace.answer_links);
  entries("Company mentioned on third-party pages",trace.third_party_pages?.filter(page=>page.mention));
  entries("Company URL on third-party pages",trace.third_party_pages?.flatMap(page=>page.links.map(url=>({url,title:"from "+page.url}))));
  if(trace.search_calls?.length){
    const section=make("details");section.append(make("summary","Queries and sources by search call"));
    for(const call of trace.search_calls){
      section.append(make("p",(call.queries||[]).join(" · ") || "Query text unavailable"));
      entries("Sources for this call",call.source_indices?.map(i=>trace.sources?.[i]).filter(Boolean),section);
    }
    parent.append(section);
  }
  if(trace.errors && Object.keys(trace.errors).length)parent.append(make("p",Object.entries(trace.errors).map(([k,n])=>k+" × "+n).join(" · ")));
}
function routingDetail(decision,label,turn,askedNode,askedPrompt){
  const detail=make("details");detail.append(make("summary",label));
  detail.append(make("p","Selector decision · "+decision.status+(turn?" · after Answer "+turn:""),"small"));
  const list=make("ul",null,"plain-list");
  for(const [node,met] of Object.entries(decision.suitable||{})){
    const prompt=node===askedNode?askedPrompt:data.routing_questions?.[node];
    const status=met===true?"Suitable":met===false?"Skipped":"Unknown",li=make("li");
    li.append(make("strong",status+" · "+(prompt||node)));
    if(node===askedNode)li.append(make("p","The buyer asked this question.","small"));
    if(decision.reasons?.[node])li.append(make("p",decision.reasons[node],"small"));
    if(decision.answered_in_last_reply?.[node])li.append(make("p","Already answered in the preceding reply.","small"));
    list.append(li);
  }
  detail.append(list,make("p","Parent reply · "+decision.parent_reply,"footnote"));return detail;
}
function appendRouting(parent,row,t){
  const turns=row.turns, source=(turns[t].sourceTurn||t+1)-1;
  let previous=source-1;
  while(previous>=0 && turns[previous].status==="skipped")previous--;
  for(const [index,label] of [[previous,"Why the buyer reached this step"],[source,"Next questions considered"]]){
    const step=turns[index];if(!step?.key || step.sourceTurn!==index+1)continue;
    for(const decision of row.routing||[]){
      if(decision.parent_reply!==step.key)continue;
      const target=decision.candidate_turn||index+2;
      if(index<source && target>source+1)continue;
      const next=turns[target-1],asked=next?.sourceTurn===target?next.node:null;
      const detail=routingDetail(decision,label,index+1,asked,asked?promptFor(row,target-1):null);
      if(index<t)detail.append(button("Open preceding reply","text-btn under",()=>showReplies([row.order],index,"Preceding reply","all",[row])));
      parent.append(detail);
    }
  }
}
function originalReply(parent,blob){
  const html=data.reply_html[blob],text=data.texts[blob];
  if(html || text){
    const reply=make("div",null,"reply-markdown");
    if(html)reply.innerHTML=html;else reply.textContent=text;
    parent.append(make("h3","Provider reply"),reply);
  }else parent.append(make("p","The original reply text is unavailable in this report.","small"));
}
function showAdditionalRouting(){
  const body=openDialog("Additional routing decisions");
  body.append(make("p","These saved decisions come from incomplete blocks or recovery receipts outside the primary comparison."));
  for(const row of data.extra_routing){
    const entry=make("details",null,"receipt");
    entry.append(make("summary","Dialogue "+String(row.id+1).padStart(3,"0")+" · "+(row.sample==="partial"?"Incomplete block":"Recovery")+" · "+labelPath(data.orders[row.order])));
    entry.addEventListener("toggle",()=>{
      if(!entry.open || entry.children.length>1)return;
      for(const decision of row.routing){
        const source=row.parents[decision.parent_reply]||{};
        const detail=routingDetail(decision,source.turn?"After Answer "+source.turn:"Saved routing",source.turn);
        originalReply(detail,source.blob);entry.append(detail);
      }
    });body.append(entry);
  }
}
function receiptNode(r,t,m) {
  const obj=r.turns[t], record=obj.key?data.answers[obj.key]:null;
  const details=make("details",null,"receipt");
  const summary=make("summary","Dialogue "+String(r.id+1).padStart(3,"0")+" · "+metricWord(metricValue(obj,m),m)
    +(t===LAST&&closingKind(r)==="named"?" · buyer named "+companyName:""));
  details.append(summary);
  details.addEventListener("toggle",()=>{
    if(!details.open || details.children.length>1)return;
    details.append(make("div",labelPath(data.orders[r.order]),"small"));
    if(t!==LAST || obj.answered){
      const source=t===LAST&&obj.sourceTurn&&obj.sourceTurn<LAST+1?" · Answer "+obj.sourceTurn:"";
      details.append(make("h3","Buyer question"+source),make("pre",promptFor(r,t)));
    }
    if(t===LAST && r.endingRecord?.conditions?.length){
      details.append(make("h3","Recorded comparison conditions"),conditionRows(r.endingRecord));
    }
    if(t===LAST && r.rulePreview?.mentioned){
      const pane=make("details");pane.append(make("summary","Check the new mention rule on this dialogue"));
      const preview=r.rulePreview.mentioned;
      pane.append(conditionRows(preview),make("p","Eligible closing · "+previewLabels[preview.kind]+". The result below belongs to the saved question.","small"));details.append(pane);
    }
    if(t===LAST&&obj.sourceTurn && obj.sourceTurn!==LAST+1)details.append(make("p",
      r.endingRecord?.kind==="stop" ? "Comparison conditions unmet. The dialogue ended on Answer "+obj.sourceTurn+"." :
      "The buyer skipped the closing question. Answer "+obj.sourceTurn+" already gave a decision.","small"));
    appendRouting(details,r,t);
    if(record && obj.answered){
      originalReply(details,record.blob);
      const notes=productNotes(record);
      if(notes.length || record.role){
        if(record.role)notes.push("Contextual mention label: "+record.role.replaceAll("_"," "));
        details.append(make("h3","Saved classification"),make("p",notes.join(" · "),"small"));
        if(record.quote)details.append(make("p",record.quote,"small"));
      }
      appendEntityEvidence(details, record);
      if(Object.keys(webMetrics).length){
        const web=make("details");web.append(make("summary","Web evidence in this reply"));
        const list=make("ul",null,"plain-list small");
        Object.entries(webMetrics).forEach(([k,label])=>{
          const event=metricValue(obj,k);list.append(make("li",label+" · "+(event===true?"Observed":event===false?"No recorded event":"Unknown")));
        });web.append(list);
        appendWebTrace(web,data.web[obj.key]);details.append(web);
      }
      details.append(make("p","Saved run "+obj.key,"footnote"));
    }else details.append(make("p",obj.status==="skipped"?"The buyer skipped this question.":"The saved dialogue has no answer for this step.","small"));
  });
  return details;
}
function showReplies(group,t,title,initialClosing="all",specificRows=null,m=state.metric) {
  const assigned=rowsFor(group),all=specificRows||assigned,body=openDialog(steps[t]+" · "+title);
  const scopeNote=make("p"),quote=make("blockquote",null,"closing-quote");body.append(scopeNote);
  const tools=make("div",null,"dialog-tools"),lab=make("label","Show "),filter=make("select");
  filter.setAttribute("aria-label","Filter saved dialogues");for(const [v,k] of [["all","All outcomes"],["yes",metricNames[m]],["no",metricWord(false,m)],["unknown","Unknown"]])filter.append(option(v,k));
  lab.append(filter);tools.append(lab);
  const endingFilter=make("select");
  if(t===LAST && hasClosing){
    const endingLabel=make("label","Buyer question ");endingFilter.setAttribute("aria-label","Filter final questions");
    endingFilter.append(option("all","All closings"));
    for(const [key,name] of Object.entries(closingLabels)){
      if(all.some(r=>closingKind(r)===key))endingFilter.append(option(key,name));
    }
    endingFilter.value=initialClosing;
    endingLabel.append(endingFilter);tools.append(endingLabel);
  }
  const list=make("div");const pager=make("div",null,"dialog-tools");
  let page=0;
  function refresh(){
    const kind=t===LAST && hasClosing?endingFilter.value:"all";
    const scope=kind==="all"?all:all.filter(r=>closingKind(r)===kind);
    const hits=scope.filter(r=>metricValue(r.turns[t],m)===true).length,unknown=scope.filter(r=>metricValue(r.turns[t],m)===null).length;
    const reached=scope.filter(r=>r.turns[t].answered && r.turns[t].sourceTurn===t+1).length;
    const count=(specificRows||kind!=="all")?scope.length+" of "+assigned.length:assigned.length;
    let coverage=reached+" reached this answer.";
    if(t===LAST && hasClosing){
      const earlier=scope.filter(r=>r.turns[t].answered && r.turns[t].sourceTurn && r.turns[t].sourceTurn<t+1).length;
      const ended=scope.filter(r=>r.turns[t].status==="skipped").length;
      coverage="Replies to the closing question · "+reached+". Earlier replies used · "+earlier+".";
      if(ended)coverage+=" Dialogues ending without a decision · "+ended+".";
    }
    scopeNote.textContent=count+" assigned dialogues"+(kind==="all"?"":" · "+closingLabels[kind])+
      ". "+coverage+" "+metricNames[m]+" · "+hits+" recorded · "+unknown+" unknown.";
    if(Object.hasOwn(checkMetrics,m)){
      const comparable=scope.filter(r=>["match","mismatch"].includes(r.turns[t].grades?.[m])).length;
      scopeNote.textContent+=" "+verificationBreakdown({assigned:scope.length,comparable,matched:hits});
    }
    const chosen=scope.filter(r=>{const value=metricValue(r.turns[t],m);
      return filter.value==="all" || (value===null?"unknown":value?"yes":"no")===filter.value;});
    list.replaceChildren();const chunk=10;const view=chosen.slice(page*chunk,(page+1)*chunk);
    const example=(kind==="named" || kind==="open") && view.find(r=>r.lastQuestion);
    quote.replaceChildren();
    if(example)quote.append(make("span","Buyer question · dialogue "+String(example.id+1).padStart(3,"0"),"rate-detail"),document.createTextNode(example.lastQuestion));
    view.forEach(r=>list.append(receiptNode(r,t,m)));pager.replaceChildren();
    if(!chosen.length){list.append(make("p","No dialogues match this outcome.","empty"));return;}
    const back=button("Previous","outline",()=>{page--;refresh();}),next=button("Next","outline",()=>{page++;refresh();});
    back.disabled=page===0;next.disabled=(page+1)*chunk>=chosen.length;
    pager.append(back,make("span",(page*chunk+1)+"–"+(page*chunk+view.length)+" of "+chosen.length,"small"),next);
  }
  filter.onchange=endingFilter.onchange=()=>{page=0;refresh();};body.append(tools,quote,list,pager);refresh();
}
function showBrief(){
  const d=openDialog("Full buyer brief");d.append(make("pre",data.brief));
  d.append(make("h3","Questions in the dialogue"));
  const ul=make("ul",null,"plain-list");ids.forEach(k=>ul.append(make("li",data.requirements[k])));d.append(ul);
  d.append(make("h3","Final decision · rule used in this study"),make("p",savedClosingText(data.design)));
  if(savedComparison){
    const count=savedComparison.count;
    if(Number.isInteger(count) && count>0)
      d.append(make("p","The comparison can include "+companyName+" and up to "+(count===1?"one eligible rival":count+" eligible rivals")+"."));
    if(savedComparison.priority?.length)d.append(make("p","Eligible rivals in priority order · "+savedComparison.priority.join(" → ")));
    d.append(make("p",(savedComparison.fallback==="stop"
      ? "If the comparison conditions fail, the dialogue ends on the previous reply."
      : "If the comparison conditions fail, the buyer can ask the open question from the brief.")
      +" Incomplete evidence can leave the closing unknown.","small"));
  }
}
function showMethod(){
  const d=openDialog("Method & data");
  function section(title,content){d.append(make("h3",title),make("p",content));}
  section("Study snapshot",agent+" · "+(data.model||"Model unavailable")+" · "+data.complete+" independent starts across "+N+" orders. "+startsPerOrder+" starts per order at the complete checkpoint. Additional recorded starts outside it: "+(data.partial||0)+".");
  if(data.extra_routing?.length)d.append(button("Inspect additional routing decisions","outline",showAdditionalRouting));
  section("What each rate measures","Each turn measures a company mention or recommendation in that reply per assigned start. A recommendation at any rank counts. Mention and recommendation classifications can have different numbers of unknown outcomes.");
  section("Closing and missing evidence","The final row uses the saved study endpoint. An earlier reply can supply the outcome if it answered the closing question or the comparison rule ended the dialogue. Mentions use that same source reply. A structurally unreached step contributes zero to the event per start. A missing reply or missing relevant classification contributes an unknown. The observed range spans recorded positives through recorded positives plus unknowns.");
  section("Weighting and shared starts","Mentions and recommendations weight each order equally. Hits@k weights each assigned start equally. An unknown outcome can be either zero or one. Identical opening histories are pooled before the questions diverge, except for planned comparisons of independent assignments. Selecting the same scope twice shows one result. For overlapping scopes the contrast cancels shared order weights.");
  section("Confidence intervals","Each full order, visibility metric and step uses brao’s beta–binomial mixture confidence sequence. The error probability is divided across "+(N*(LAST+1)*2)+" mention and recommendation series. Bounds use every possible completion of unknown outcomes. Equal-weight bounds are combined with signed weights for A minus B. These intervals cover the mention and recommendation contrasts jointly at the selected level under independent repeats and stable probabilities per order.");
  if(Object.keys(webMetrics).length)section("Web evidence","Each event uses the saved trace of the corresponding reply. The available web events share a separate confidence allowance across "+(Object.keys(webMetrics).length*N*(LAST+1))+" order, event and turn combinations. A missing trace leaves the event unknown.");
  section("Final questions and ranks","Hits@k counts starts where the company was recommended in the first k positions. A recommendation at possible ranks 1–2 counts for Hits@3 and stays unknown for Hits@1. The intervals cover the configured cutoffs, orders and answers together. Closing shares have their own intervals. Overlapping order weights cancel in comparisons.");
  const reference=make("a","Howard et al. · Time-uniform confidence sequences");reference.href="https://doi.org/10.1214/20-AOS1991";reference.target="_blank";reference.rel="noopener";d.append(reference);
  section("Autodiscovery","All path pairs compares each distinct buyer history through the selected answer with every other history once. The saved order of paths sets A and B. At the final decision the histories are complete requirement orders. Branch summaries compares each opening with the remaining openings and compares continuations under a shared opening. Both views include zero recorded outcomes. Ranking uses the end of the observed A minus B range closest to zero. The confidence interval includes sampling uncertainty. When it includes zero, these dialogues leave the direction of the difference unresolved.");
  section("Source",data.study+" · "+data.report);
}
function magnitude(d){return Math.max(0,d.lo,-d.hi);}
function signedGap(d){return d.lo>0?d.lo:d.hi<0?d.hi:0;}
function screen(t,m,sort=state.sort,scope=state.scope){
  const patterns=[],scopes=new Map();
  function measure(path){
    const key=selector(path);
    if(!scopes.has(key)){const orders=indices(path,[]);scopes.set(key,{orders,stats:summary(orders,t,m)});}
    return scopes.get(key);
  }
  function add(a,b){
    const {orders:left,stats:aStats}=measure(a),{orders:right,stats:bStats}=measure(b);
    if(hasWebMetric(m)&&(aStats.n===aStats.u||bStats.n===bStats.u))return;
    if(Object.hasOwn(rankMetrics,m)&&(!aStats.n||!bStats.n))return;
    const d=difference(left,right,t,m);
    patterns.push({a,b,left,right,d,aStats,bStats,magnitude:magnitude(d)});
  }
  if(scope==="pairs"){
    const depth=topicDepth(t), paths=new Map();
    for(const order of data.orders){
      const path=order.slice(0,depth);paths.set(path.join(","),path);
    }
    const choices=[...paths.values()];
    choices.forEach((a,i)=>{for(const b of choices.slice(i+1))add(a,b);});
  }else{
    const depth=topicDepth(t),parents=new Map();
    for(const order of data.orders)for(let length=0;length<depth;length++){
      const parent=order.slice(0,length);parents.set(parent.join(","),parent);
    }
    for(const parent of parents.values()){
      const children=ids.filter(k=>data.orders.some(o=>startsWith(o,[...parent,k])));
      if(children.length<2)continue;
      for(const key of (children.length===2?[children[0]]:children)){
        const path=[...parent,key],other=children.filter(k=>k!==key);
        add(path,other.length===1?[...parent,other[0]]:[SIBLINGS,...path]);
      }
    }
  }
  const visible=sort==="negative"?patterns.filter(p=>p.d.hi<0):patterns;
  function score(p){return sort==="absolute"?p.magnitude:signedGap(p.d);}
  const direction=sort==="ascending"||sort==="negative"?1:-1;
  return visible.sort((p,q)=>direction*(score(p)-score(q)));
}
function renderPatterns(){
  const results=screen(state.scan,state.metric),total=summary(data.orders.map((_,i)=>i),state.scan);
  $("pattern-note").textContent=steps[state.scan]+" · "+metricNames[state.metric]+" · "+total.h+"/"+total.n+
    " recorded · "+total.u+" unknown · "+results.length+" comparisons";
  enumerationFindings(results,state.level,p=>{
    const paths=[p.a,p.b],branches=[p.aStats,p.bStats].map((s,i)=>
      [orderOutline(paths[i]),rateButton(s,i?p.right:p.left,state.scan,labelPath(paths[i]))]);
    return {branches,url:fragmentFor(paths,true),gap:range(p.d.lo,p.d.hi," pp",true),
      interval:bounds(p.d.cil,p.d.ciu," pp",true)};
  },hasWebMetric(state.metric)&&total.u===total.n?"No known observations for this event at this turn.":
    "No eligible path pairs for this selection.");
}
function downloadJson(name,content){
  const url=URL.createObjectURL(new Blob([JSON.stringify(content,null,2)],{type:"application/json"}));
  const link=make("a");link.href=url;link.download=name;document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),5000);
}
function findingsExport(){
  const reports=screen(state.scan,state.metric).map(p=>({
    select_a:selector(p.a),select_b:selector(p.b),path_a:p.a, path_b:p.b[0]===REST?{other_openings_than:p.a[0]}:p.b, orders_a:p.left.map(i=>data.orders[i]),orders_b:p.right.map(i=>data.orders[i]),
    a:p.aStats,b:p.bStats,gap_pp:[p.d.lo,p.d.hi],interval_pp:[p.d.cil,p.d.ciu],
    difference_pp:{observed:[p.d.lo,p.d.hi],interval:[p.d.cil,p.d.ciu]},signed_gap_pp:signedGap(p.d),
    dialogue_ids_a:rowsFor(p.left).map(r=>r.id),dialogue_ids_b:rowsFor(p.right).map(r=>r.id),
  }));
  downloadJson("funnel-findings.json",{study:data.study,source:data.report,complete_starts:data.complete,
    provider:data.design.provider,box:data.design.harness,metric:metricId(state.metric),metric_label:metricNames[state.metric],metric_id:metricId(state.metric),
    turn:state.scan===LAST?"final":state.scan+1,step:steps[state.scan],sort:state.sort,scope:state.scope,confidence:state.level,status:"exploratory",
    weighting:"equal full orders",denominator:"all assigned independent starts",source_dialogue_ids:"zero-based start IDs in the saved report",comparisons:reports});
}
function followUp(){
  const body=openDialog("Plan more dialogues");
  body.append(make("p",labelPath(state.paths[0])+"  /  "+labelPath(state.paths[1])));
  const bar=make("div",null,"dialog-tools"),l=make("label","Answer "),step=make("select");
  steps.forEach((name,i)=>step.append(option(i,name)));step.value=String(state.scan);l.append(step);
  const width=make("label","Target half-width (pp) "),value=make("input");value.type="number";value.min="0.1";value.max="100";value.step="0.1";value.value="5";width.append(value);
  bar.append(l,width);body.append(bar);
  const status=make("p",null,"small"),code=make("pre",null,"code"),previewLabel=make("h3","CLI plan from this report");
  const command=make("pre",null,"code");
  const save=button("Download dialogue plan","outline",()=>downloadJson("funnel-follow-up.json",spec()));
  let target;
  function spec(){
    return {status:"offline proposal",study:data.study,source:data.report,source_starts:data.complete,
      target,paths:state.paths.map((p,i)=>p[0]===REST?{other_openings_than:state.paths[1-i][0]}:p[0]===SIBLINGS?{other_siblings_than:p.slice(1)}:p),
      turn:Number(step.value)===LAST?"final":Number(step.value)+1,metric:metricId(state.metric),
      confidence:state.level,half_width_pp:Number(value.value),requires_new_budget:true};
  }
  function update(){
    const selected=selections(),t=Number(step.value),shared=commonScope(selected,t);
    target=shared?"shared rate":"difference";let mode;
    if(shared)mode="This step has one shared sample. The plan targets its rate.";
    else mode="The plan targets the interval for A minus B at this answer.";
    status.textContent=mode+" The plan uses saved observations. Set REPORT to this report’s path to read the same plan in the CLI.";
    const invalid=!value.value || !Number.isFinite(value.valueAsNumber) || value.valueAsNumber<=0 || value.valueAsNumber>100;
    save.disabled=invalid;
    code.textContent=invalid?"Enter a target above 0 and up to 100 percentage points.":JSON.stringify(spec(),null,2);
    command.hidden=previewLabel.hidden=invalid;
    if(!command.hidden){
      const paths=state.paths.map(selector);
      const quote=s=>"'"+s.replaceAll("'","'\\''")+"'";
      command.textContent='brao report plan-more "$REPORT" --a '+quote(paths[0])+" --b "+quote(paths[1])+
        " --turn "+(t===LAST?"final":t+1)+" --metric "+metricId(state.metric)+
        " --confidence "+state.level+" --half-width-pp "+value.value;
    }
  }
  step.onchange=update;value.oninput=update;const details=make("details");details.append(make("summary","Follow-up specification"),code);
  body.append(status,previewLabel,command,details,save);update();
}
function render(focusId,showAnswer=false){
  const selected=selections();
  enumerationLayout(state.view);
  $("paths").replaceChildren(...(state.view === "compare" ? [0,1] : [0]).map(renderPath));
  $("path-hint").textContent = "";
  $("metric-m").setAttribute("aria-pressed",String(state.metric==="m"));
  $("metric-r").setAttribute("aria-pressed",String(state.metric==="r"));
  $("metric-check").value=Object.hasOwn(checkMetrics,state.metric)?state.metric:"";
  $("metric-check").dataset.active=String(Object.hasOwn(checkMetrics,state.metric));
  $("metric-web").value=hasWebMetric(state.metric)?state.metric:"";
  $("metric-web").dataset.active=String(hasWebMetric(state.metric));
  $("metric-rank").value=Object.hasOwn(rankMetrics,state.metric)?state.metric:"";
  $("metric-rank").dataset.active=String(!!$("metric-rank").value);
  $("metric-compact").value=state.metric;
  $("pattern-turn").value=String(state.scan);$("pattern-sort").value=state.sort;$("pattern-scope").value=state.scope;$("level").value=String(state.level);
  if (state.view === "discovery") renderPatterns(); else renderTable(selected);
  writeFragment(showAnswer);
  if(focusId)$(focusId)?.focus({preventScroll:true});
}
const startsByOrder=data.orders.map((_,i)=>rowsFor([i]).length);
const leastStarts=Math.min(...startsByOrder),mostStarts=Math.max(...startsByOrder);
const startsPerOrder=leastStarts===mostStarts?String(leastStarts):leastStarts+"–"+mostStarts;
const closingReplies=data.rows.filter(r=>r.turns[LAST].answered&&r.turns[LAST].sourceTurn===LAST+1).length;
$("title").textContent=companyName+" dialogue funnel";document.title=companyName+" · Dialogue funnel · brao";
$("level").replaceChildren(...data.levels.map(level=>option(level,level+"% interval")));
$("meta").append(...["Enumerate",buyerModeLabel(data.design.buyer_mode),agent,data.model || "Model not recorded",data.complete+" dialogue starts",N+" orders",startsPerOrder+" starts per order",hasClosing ? closingReplies+" replies to the closing question" : "No separate closing question"].map(s=>make("span",s)));
steps.forEach((s,i)=>$("pattern-turn").append(option(i,s)));
$("brief").onclick=showBrief;$("method").onclick=showMethod;$("follow").onclick=followUp;$("download").onclick=findingsExport;
for(const m of ["r","m"])$("metric-"+m).onclick=()=>{state.metric=m;render();};
const compact=$("metric-compact"),webPicker=$("metric-web");
for(const [label,metrics] of [["Visibility",{r:"Recommended",...rankMetrics,m:"Mentioned"}],["Verification",checkMetrics],["Web evidence",webMetrics]]){
  if(!Object.keys(metrics).length)continue;
  const optgroup=make("optgroup");optgroup.label=label;compact.append(optgroup);
  for(const [key,name] of Object.entries(metrics)){
    optgroup.append(option(key,name));
    if(Object.hasOwn(checkMetrics,key))$("metric-check").append(option(key,name));
    if(hasWebMetric(key))webPicker.append(option(key,name));
    if(Object.hasOwn(rankMetrics,key))$("metric-rank").append(option(key,name));
  }
}
webPicker.hidden=!Object.keys(webMetrics).length;
$("metric-rank").hidden=!data.hits_at.length;
$("metric-check").hidden=!Object.keys(checkMetrics).length;
$("metric-check").onchange=$("metric-rank").onchange=webPicker.onchange=compact.onchange=e=>{state.metric=e.target.value;render();};
$("level").onchange=()=>{state.level=Number($("level").value);render();};
$("pattern-sort").onchange=()=>{state.sort=$("pattern-sort").value;renderPatterns();writeFragment();};
$("pattern-scope").onchange=()=>{state.scope=$("pattern-scope").value;renderPatterns();writeFragment();};
$("pattern-turn").onchange=()=>{state.scan=Number($("pattern-turn").value);render();};
$("swap").onclick=()=>{state.paths.reverse();render();};
function restoreView(){
  const showAnswer=readFragment();
  render(null,showAnswer);
  if(showAnswer)focusAnswer();
}
restoreView();
window.addEventListener("hashchange",restoreView);
