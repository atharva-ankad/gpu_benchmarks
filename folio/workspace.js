const paths = {
  search:'M20 20l-5-5 M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0',
  folder:'M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z M3 10h18',
  stats:'M4 19v-6m5 6V5m5 14V9m5 10V3', add:'M12 5v14 M5 12h14',
  cpu:'M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3m14-6h3m-3 6h3',
  close:'M6 6l12 12M6 18L18 6', right:'M5 12h14m-6-6 6 6-6 6',left:'M19 12H5m6-6-6 6 6 6',
  file:'M5 3h9l5 5v13H5zM14 3v6h5M9 13h6m-6 4h4',
  photo:'M3 4h18v16H3zM3 16l5-5 5 5 3-3 5 5 M16 8h.1v.1H16z',
  layers:'M2 8l10-5 10 5-10 5zM2 12l10 5 10-5M2 16l10 5 10-5',
  lock:'M5 10h14v11H5zM8 10V7a4 4 0 0 1 8 0v3m-4 4v3',
  upload:'M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5',down:'M6 9l6 6 6-6',
  spark:'M10 3c1 7 2 8 8 9-6 1-7 2-8 9-1-7-2-8-8-9 6-1 7-2 8-9M19 2v6m-3-3h6',
  clock:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
  check:'M4 12l5 5L20 6', info:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 11v5m0-9v.2',
}
const icon=(name,size=18)=>`<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`
const esc=s=>String(s??'').replace(/[&<>"']/g,x=>'&#'+x.charCodeAt(0)+';')
const bytes=b=>{if(!b)return '0 B'; const i=Math.min(3,Math.floor(Math.log(b)/Math.log(1024)));return (b/1024**i).toFixed(i===0?0:2)+' '+['B','KiB','MiB','GiB'][i]}
const ms=n=>n>=1000?(n/1000).toFixed(2)+' s':n.toFixed(2)+' ms'
const methods={int8:'INT8',fp16:'FP16',binary:'Binary'}
for(const [k,n] of Object.entries({merge:'Merge',pool:'Pool',diverse:'Diversity',random:'Random'})){
  for(const f of [2,4,8])methods[k+'-'+f]=n+' · '+100/f+'%'
}
const wave=`<svg class="wave" viewBox="0 0 820 300" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="ink"><stop stop-color="#009b90" stop-opacity="0"/><stop offset=".48" stop-color="#16ac97"/><stop offset="1" stop-color="#568bca"/></linearGradient></defs>
${Array.from({length:50},(_,i)=>`<path d="M-5 ${80+i*2} C205 ${310-i*3},325 ${-120+3*i},520 ${55+2.6*i} S740 ${-70+3*i},865 ${40+i*1.7}" fill="none" stroke="url(#ink)" stroke-width="1.05"/>`).join('')}</svg>`
const logo='<svg width="37" height="37" viewBox="0 0 38 38" aria-hidden="true"><path fill="#0e565b" d="M3 12L20 3l15 7v8L19 27 3 20Z"/><path fill="#0f807b" d="M3 23l16 7 16-9v7l-16 9L3 30z"/><path fill="#46c6ad" d="M3 12l17-9 15 7-16 9z"/></svg>'
const button=(action,text,ic,cls='')=>`<button type="button" data-do="${action}" class="${cls}">${ic?icon(ic):''}${text}</button>`
const methodFor=(v,t)=>t==='image'&&v.method.includes('-')?'int8':v.method
const trackLabel=t=>t==='document'?'Documents':'Images'
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0)

export default function({parentElement,data:d,setTriggerValue}){
 const el=parentElement.querySelector('#workspace')
 if(!el||!d)return
 const v={...d.view}, files=d.files
 let res=d.results
 const byId=Object.fromEntries(files.map(f=>[f.id,f]))
 const $=s=>el.querySelector(s)
 let busy=false
 function request(action,extra={},label='Working locally…'){
   if(busy)return
   busy=true
   if($('dialog').open)$('dialog').close()
   $('#busy span').textContent=label
   $('#busy').hidden=false
   el.inert=true
   setTriggerValue('request',{...v,action,...extra,ticket:crypto.randomUUID()})
 }
 function note(text,error=false){
   $('#message').innerHTML=`<div class="note ${error?'error':''}">${icon(error?'info':'check')}<span>${esc(text)}</span><button data-do="dismiss" aria-label="Dismiss">${icon('close')}</button></div>`
 }
 function card(f,n=1,score=null,rank=null){
   const pdf=f.track==='document'||f.name.endsWith('.pdf')
   const pic=f.picture||d.pictures[f.id+'-'+n]
   return `<button class="card" data-do="${f.picture?'example':'preview'}" data-id="${f.id||''}" data-n="${n}" data-sample="${esc(f.name)}">
   <div class="cover ${pdf?'page':''}"><img alt="" src="${pic}">${rank?`<b class="rank">#${rank}</b>`:''}</div>
   <div class="caption"><span class="type ${pdf?'pdf':''}">${icon(pdf?'file':'photo',17)}</span><div><strong title="${esc(f.name)}">${esc(f.name)}</strong>
   <small>${pdf?(score===null?(f.pages?f.pages+' page'+(f.pages===1?'':'s'):'PDF'):'Page '+n):'Image'}${score===null?'':` · ${pdf?'MaxSim':'Cosine'} <b>${score.toFixed(4)}</b>`}</small></div></div></button>`
 }
 function picker(allowCompare=true){
   const list=Object.entries(methods).map(([k,n],i)=>(i===3?'</optgroup><optgroup label="Pages only · rows retained">':'')+`<option value="${k}" ${k===v.method?'selected':''}>${n}</option>`).join('')
   const options=`<label class="select">${icon('layers',16)}<span>Compression</span><select aria-label="Compression method" id="method"><optgroup label="Both tracks">${list}</optgroup></select>${icon('down',14)}</label>
   `
   return options+(allowCompare?`<label class="compare"><input id="compare" type="checkbox" ${v.compare?'checked':''} ${v.method==='fp16'?'disabled':''}><i></i>Compare with FP16</label>`:"")
 }
 function stats(){
   const size=sum(files,f=>f.sizes[methodFor(v,f.track)]), base=sum(files,f=>f.sizes.fp16)
   const saved=base?((1-size/base)*100).toFixed(1)+'%':'—'
   const rows=[['layers','Selected index',bytes(size)],['stats','Saved vs FP16',saved],['clock','Last search',res?ms(res.ms):'—'],['cpu','Process RAM',bytes(d.memory.rss_bytes)],['cpu','CUDA allocated',d.ready?bytes(d.memory.allocated):'—']]
   return `<div class="stats">${rows.map(([ic,n,x])=>`<div><small>${icon(ic,15)}${n}</small><b>${x}</b></div>`).join('')}</div>`
 }
 function results(){
   if(!res)return ''
   return `<div class="section"><h2>Search results</h2>${button('stats','View timings','clock','link')}</div>
   ${Object.entries(res.tracks).map(([t,r])=>`<div class="result"><div class="row"><h3>${icon(t==='image'?'photo':'file')}${trackLabel(t)}</h3><small>${t==='image'?'SigLIP · Cosine':'ColModernVBERT · MaxSim'} · Higher is better</small></div>
   ${r.truncated?'<p>SigLIP used its 64-token limit for this query.</p>':''}
   <div class="pair ${Object.keys(r.variants).length>1?'dual':''}">${Object.entries(r.variants).map(([m,g])=>`<section><div class="row summary"><b>${methods[m]}</b><small>${bytes(sum(files.filter(f=>f.track===t),f=>f.sizes[m]))} · Scan ${ms(g.ms)}</small></div><div class="cards">${g.hits.map((h,i)=>card(byId[h.id],h.page,h.score,i+1)).join('')}</div></section>`).join('')}</div></div>`).join('')}`
 }
 function home(){
   const example=!files.length
   return `<div class="hero">${wave}<div class="hero-inner"><h1>Semantic search</h1><p>Find pages and images by describing what you’re looking for.</p>
   <form id="query">${icon('search',23)}<input type="search" id="q" aria-label="Search your library" maxlength="256" value="${esc(v.text)}" placeholder="${window.innerWidth<720?'Search your library…':'Search your library in natural language…'}" autocomplete="off" required>
   <button class="primary search">Search ${icon('right',17)}</button></form>
   <div class="controls"><div class="scopes">${Object.entries({all:'All files',document:'Documents',image:'Images'}).map(([k,n])=>`<button data-do="scope" data-id="${k}" aria-pressed="${v.scope===k}">${n}</button>`).join('')}</div>${picker()}</div>
   ${v.method.includes('-')?'<small class="hint">Page retention applies to PDFs. Images use INT8.</small>':''}</div></div>
   ${files.length?stats():''}
   ${res?results():`<div class="section"><div><h2>${example?'Sample collection':'Recently indexed'}</h2><p>${example?'Try these four local files, or add your own to get started.':files.length+' files · '+sum(files,f=>f.pages)+' searchable pages and images'}</p></div>
   ${example?button('samples','Load samples','spark','secondary'):button('library','Open library','folder','link')}</div>
   <div class="cards">${(example?d.samples:files.slice(0,4)).map(f=>card(f)).join('')}</div>
   ${!example&&files.some(f=>f.name==='Orbital mission.pdf')?`<div class="examples">Try a search ${['When is the rocket launch scheduled?','An astronaut in a space suit','Solar power at noon'].map(t=>button('suggest',t)).join('')}</div>`:''}`}`
 }
 function library(){
   const filtered=files.filter(f=>f.name.toLowerCase().includes(v.filter.toLowerCase()))
   const page=v.page
   return `<div class="section"><div><h1>Library</h1><p>${files.length} files · ${sum(files,f=>f.pages)} searchable pages and images</p></div>${button('refresh','Refresh','folder','secondary')}</div>
   <form id="filter">${icon('search')}<input aria-label="Filter files" placeholder="Filter by filename" value="${esc(v.filter)}"><button class="secondary">Filter</button></form>
   ${files.length?`<div class="cards">${filtered.slice(12*page,12*page+12).map(f=>card(f)).join('')||'<p>No matching files.</p>'}</div>`:`<p>Your library is empty. Upload files or load the sample collection.</p>${button('samples','Load samples','spark','secondary')}`}
   <div class="pages">${page?button('prev','Previous','left','secondary'):''}${filtered.length>12?'Page '+(page+1)+' of '+Math.ceil(filtered.length/12):''}${(page+1)*12<filtered.length?button('next','Next','right','secondary'):''}</div>
   <p class="path">Local folder · ${esc(d.root)}</p>`
 }
 function insights(){
   const mem=d.memory
   return `<div class="section"><div><h1>Performance</h1><p>Measured on this machine · ${esc(d.device)}</p></div>${button('refresh','Refresh readings','stats','secondary')}</div>
   ${stats()}<section class="panel"><div class="row"><h2>Index storage</h2>${picker(false)}</div>
   <div class="scroll"><table><thead><tr><th>Track</th><th>Method</th><th>FP16</th><th>Selected</th><th>Saved</th><th>Build & write</th></tr></thead>
   <tbody>${['document','image'].map(t=>{
     const items=files.filter(f=>f.track===t),m=methodFor(v,t),base=sum(items,i=>i.sizes.fp16),now=sum(items,i=>i.sizes[m])
     return `<tr><td>${trackLabel(t)}</td><td>${methods[m]}</td><td>${bytes(base)}</td><td>${bytes(now)}</td><td>${base?((1-now/base)*100).toFixed(2)+'%':'—'}</td><td>${ms(sum(items,f=>f.build_ms[m]))}</td></tr>`
   }).join('')}</tbody></table></div>
   <p>Logical file sizes include index metadata. All variants are retained for comparison (${bytes(sum(files,f=>sum(Object.values(f.sizes),x=>x)))} in total). Savings compare individual representations. Originals and previews are separate. Build time includes compression and segment writes.</p></section>
   <section class="panel"><h2>Search breakdown</h2>${res?`<p>“${esc(res.text)}” · ${ms(res.ms)} total</p>
   <div class="scroll"><table><thead><tr><th>Track</th><th>Method</th><th>Model switch</th><th>Encode</th><th>Scan</th></tr></thead><tbody>${Object.entries(res.tracks).map(([t,r])=>Object.entries(r.variants).map(([m,g],i)=>`<tr><td>${trackLabel(t)}</td><td>${methods[m]}</td><td>${i?'Shared':ms(r.load)}</td><td>${i?'Shared':ms(r.encode)}</td><td>${ms(g.ms)}</td></tr>`).join('')).join('')}</tbody></table></div>
   <p>Peak CUDA allocation during the last search · ${bytes(res.memory.peak)}. Timing includes model changes, query encoding and every requested scan. The FP16 comparison runs second using the same query vector. A single request is sensitive to cache and load.</p>`:'<p>Run a search to see the measured time for each stage.</p>'}</section>
   <section class="panel"><div class="row"><h2>Memory</h2>${button('release','Unload encoder','cpu','secondary')}</div>
   <p>Process RAM is current RSS. Peak RSS since startup · ${bytes(mem.process_peak_rss_bytes)}.</p>
   <p>${d.ready?'CUDA tensors · '+bytes(mem.allocated)+' allocated · '+bytes(mem.reserved)+' reserved by PyTorch · '+bytes(mem.total)+' device capacity. Other processes and driver overhead are excluded.':'CUDA unavailable. Check your GPU environment.'}</p></section>`
 }
 function draw(){
   el.inert=false
   el.innerHTML=`<header><div class="wrap top"><div class="brand">${logo}Folio</div><nav>${[['search','Search','search'],['library','Library','folder'],['stats','Performance','stats']].map(([k,n,ic])=>button(k,n,ic,k===v.screen?'active':'')).join('')}</nav>
   <div class="device"><i class="${d.ready?'':'off'}"></i>${esc(d.device.replace('NVIDIA GeForce ',''))}</div>${button('add','Add files','add','primary')}</div></header>
   <main class="wrap"><div id="message" role="status"></div>${v.screen==='search'?home():v.screen==='library'?library():insights()}
   <footer>${icon('lock',15)} Local only · Your files stay on this device <span>ColModernVBERT &nbsp; / &nbsp; SigLIP</span></footer></main>
   <dialog></dialog><div hidden id="busy" role="status"><div><i></i><span></span><small>Working on this device</small></div></div>`
   if($('#q'))$('#q').oninput=e=>v.text=e.target.value
   if($('#method'))$('#method').onchange=e=>{
      v.method=e.target.value
      if(v.method==='fp16')v.compare=false
      if(res&&v.screen==='search'&&v.text.trim())run()
      else{if(v.screen==='search')res=null;draw()}
   }
   if($('#compare'))$('#compare').onchange=e=>{v.compare=e.target.checked;if(res&&v.screen==='search'&&v.text.trim())run()}
   if($('#query'))$('#query').onsubmit=e=>{e.preventDefault();run()}
   if($('#filter'))$('#filter').onsubmit=e=>{e.preventDefault();v.page=0;v.filter=$('#filter input').value;request('view')}
   if(!d.ready)note("CUDA is unavailable. Check the GPU and launch environment before indexing or searching.",true)
 }
 function run(){
   if(!v.text.trim())return note('Describe what you want to find.',true)
   if(!files.length)return note('Load the sample collection or add files before searching.',true)
   request('search',{},'Searching your library…')
 }
 function modal(body){
   const box=$('dialog')
   box.innerHTML=`<button aria-label="Close" class="close" data-do="close">${icon('close')}</button>`+body
   box.showModal()
   box.onclick=e=>{if(e.target===box) {const r=box.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)box.close()}}
 }
 function preview(pic,f,n){
   modal(`<h2>${esc(f.name)}</h2><img class="preview" src="${pic}" alt="File preview">
     ${f.id?`<div class="row">${n>1?button('backpage','Previous','left','secondary'):''} <b>${f.track==='document'?'Page '+n+' of '+f.pages:bytes(f.bytes)}</b> ${n<f.pages?button('forwardpage','Next','right','secondary'):''}</div>
     <p class="path">${esc(d.root+'/'+f.id+'/'+f.original)}</p>`:button('samples','Load samples','spark','secondary')}`)
 }
 function upload(){
   modal(`<h2>Add files</h2><p>Index PDFs and images on this device.</p><label class="drop" tabindex="0">${icon('upload',32)}<b>Drop files here or browse</b><small>PDF, JPG, PNG or WebP · 24 MiB per batch</small><input type="file" multiple hidden accept=".pdf,.jpg,.jpeg,.png,.webp"></label><div id="chosen"></div><button id="submit" class="primary" disabled>Index files ${icon('right')}</button>`)
   const zone=$('.drop'),input=$('.drop input'),submit=$('#submit')
   let chosen=[]
   function choose(list){
      chosen=Array.from(list)
      const total=sum(chosen,f=>f.size), invalid=total>24*1024*1024||chosen.length>20
      $('#chosen').textContent=invalid?'Choose up to 20 files totaling 24 MiB or less.':chosen.map(f=>f.name).join(', ')
      submit.disabled=invalid||!chosen.length
      submit.textContent=chosen.length?'Index '+chosen.length+' file'+(chosen.length===1?'':'s'):'Index files'
   }
   input.onchange=()=>choose(input.files)
   zone.onkeydown=e=>{if(e.key==='Enter'||e.key===' ')input.click()}
   zone.ondragover=e=>{e.preventDefault();zone.classList.add('over')}
   zone.ondragleave=()=>zone.classList.remove('over')
   zone.ondrop=e=>{e.preventDefault();zone.classList.remove('over');choose(e.dataTransfer.files)}
   submit.onclick=async()=>{
      submit.disabled=true
      try{
       const payload=await Promise.all(chosen.map(f=>new Promise((resolve,reject)=>{
        const reader=new FileReader()
        reader.onload=()=>resolve({name:f.name,content:reader.result.split(',')[1]})
        reader.onerror=reject
        reader.readAsDataURL(f)
       })))
       request('add',{files:payload},'Indexing files…')
      }catch{$('#chosen').textContent='Cannot read this selection. Please choose the files again.';submit.disabled=false}
   }
 }
 el.onclick=e=>{
   const btn=e.target.closest('[data-do]')
   if(!btn||busy)return
   const {do:a,id,n,sample}=btn.dataset
   if(['search','library','stats'].includes(a)){
      v.screen=a
      if(a==='search'&&res&&v.text.trim()&&Object.entries(res.tracks).some(([t,r])=>!r.variants[methodFor(v,t)]||v.compare!==(Object.keys(r.variants).length===2))){run();return}
      if(a==='library'&&v.filter){v.filter='';v.page=0;request('view')}else draw()
   }else if(a==='add')upload()
   else if(a==='close')$('dialog').close()
   else if(a==='samples')request('samples',{},'Indexing the sample collection…')
   else if(a==='suggest'){v.text=btn.textContent;v.scope='all';run()}
   else if(a==='scope'){v.scope=id;if(res&&v.text.trim())run();else draw()}
   else if(a==='dismiss')$('#message').innerHTML=''
   else if(a==='example')preview(d.samples.find(f=>f.name===sample).picture,{name:sample},1)
   else if(a==='preview')request('preview',{id,number:Number(n)},'Opening preview…')
   else if(a==='backpage'||a==='forwardpage')request('preview',{id:d.preview.id,number:d.preview.page+(a==='backpage'?-1:1)})
   else if(a==='next'||a==='prev'){v.page+=a==='next'?1:-1;request('view')}
   else if(a==='refresh'||a==='release')request(a)
 }
 draw()
 if(d.notice||d.errors.length)note([d.notice,...d.errors].filter(Boolean).join('\n'),!!d.errors.length)
 if(d.preview)preview(d.preview.picture,byId[d.preview.id],d.preview.page)
}
