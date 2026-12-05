export const $=id=>document.getElementById(id);
export const engineName={pystan2:'PyStan 2',httpstan:'PyStan 3 / httpstan',cmdstan:'CmdStan'};
export const osName=x=>x?.startsWith('windows')?'Windows':x?.startsWith('macos')?'macOS':x?.startsWith('ubuntu')?'Linux':x;
export const shortOS=x=>({Windows:'Win',macOS:'Mac',Linux:'Linux'})[osName(x)]||x;
export const finite=x=>typeof x==='number'&&Number.isFinite(x);
export const fmt=(x,n=3)=>finite(x)?(x!==0&&Math.abs(x)<.001?x.toExponential(2):x.toLocaleString('en-US',{maximumFractionDigits:n})):'\u2014';
export const text=(tag,value,cls)=>{let e=document.createElement(tag);e.textContent=value??'\u2014';if(cls)e.className=cls;return e};
export const badge=(s,label)=>text('span',label??s?.replaceAll('_',' ')??'Unavailable','chip '+(s||''));
export function optionList(el,items,all=true){const v=el.value;el.replaceChildren();if(all)el.add(new Option('All',''));for(const [id,label] of items)el.add(new Option(label,id));if([...el.options].some(o=>o.value===v))el.value=v;}
export function link(label,url){let a=text('a',label);a.href=url;return a;}
export function table(container,headers,rows){const t=document.createElement('table'),h=t.createTHead().insertRow(),b=t.createTBody();headers.forEach(x=>h.append(text('th',x)));for(const row of rows){let r=b.insertRow();for(const x of row){let c=r.insertCell();if(x instanceof Node)c.append(x);else c.textContent=x??'\u2014';}}container.replaceChildren(t);return t;}
export const json=async path=>{const r=await fetch('data/'+path);if(!r.ok)throw Error(`${path}: HTTP ${r.status}`);return r.json()};
export async function load(){let [meta,overview]=await Promise.all([json('metadata.json'),json('overview.json')]);const collection=meta.artifact_collection;const attempt=collection?`plan attempt ${meta.run_attempt}; results through attempt ${collection.attempt_cutoff}`:`attempt ${meta.run_attempt}`;$('run-info').textContent=meta.started_at?`${meta.profile} | ${meta.started_at} UTC | run ${meta.run_id} / ${attempt} | ${meta.models} posterior cases`:'No published benchmark run yet.';return {meta,overview};}
export function notice(s){$('notice').hidden=false;$('notice').textContent=s;}
export function filters(meta,groups){optionList($('engine'),(meta.engines||[]).map(x=>[x,engineName[x]||x]));optionList($('runner'),(meta.runners||[]).map(x=>[x,osName(x)]));if($('status'))optionList($('status'),[...new Set(groups.map(x=>x.status))].sort().map(x=>[x,x.replaceAll('_',' ')]));}
export function matches(r){return (!$('engine').value||r.engine===$('engine').value)&&(!$('runner').value||r.runner===$('runner').value)&&(!$('status')||!$('status').value||r.status===$('status').value)&&r.case.toLowerCase().includes($('search').value.toLowerCase());}
export const downloads=['results.csv','model_summary.csv','parameters.csv','peer_comparisons.csv','excluded.csv','jobs.csv','metadata.json','plan.json','summary.md'];
