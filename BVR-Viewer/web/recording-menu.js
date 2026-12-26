// Directory selection changes the library independently of the open recording.
const el=id=>document.getElementById(id);
const storageKey='bvrgym-recording-directory';
const pageSize=60;
const dateFormat=new Intl.DateTimeFormat('tr-TR',{day:'2-digit',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit'});
const searchKey=value=>value.toLocaleLowerCase('tr').trim();

async function api(path,payload,signal){
  const options=payload?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}:{};
  const response=await fetch(path,{...options,signal});
  const result=await response.json().catch(exc=>{
    if(response.ok)throw exc;
    return {};
  });
  signal?.throwIfAborted();
  if(!response.ok)throw new Error(result.error||'Dizin açılamadı');
  return result;
}

export function setupRecordingMenu({open,current}){
  const library=el('recording-library'),search=el('record-search'),status=el('catalog-status');
  const panel=el('record-options'),source=el('record-source'),parent=el('record-parent');
  const picker=el('change-directory'),reload=el('refresh-library'),more=el('more-recordings');
  let busy=false,catalogRequest=null,path=null,canGoUp=false,entries=[],signature=null,matches=[],shown=0;

  function error(message){
    el('record-error').hidden=!message;
    el('record-error').textContent=message;
  }

  function updatePath(next){
    if(!next||source.textContent===next)return;
    source.textContent=next;
    source.title=next;
  }

  function resultStatus(){
    if(signature===null){status.textContent='';return;}
    const folders=matches.filter(entry=>entry.kind==='folder').length;
    status.textContent=folders+' klasör · '+(matches.length-folders)+' kayıt';
  }

  function updateControls(){
    parent.disabled=busy||!canGoUp;
    picker.disabled=reload.disabled=busy;
    more.disabled=busy||Boolean(catalogRequest);
    library.setAttribute('aria-busy',String(busy||Boolean(catalogRequest)));
  }

  async function browse(message,action){
    if(busy)return;
    catalogRequest?.abort();
    const request=new AbortController();
    const signal=AbortSignal.any([request.signal,AbortSignal.timeout(5000)]);
    catalogRequest=request;
    status.textContent=message;
    error('');
    updateControls();
    try{await action(signal);}
    catch(exc){
      if(!request.signal.aborted){
        error(exc.name==='TimeoutError'?'Klasör zamanında açılamadı. Yenileyebilir veya başka bir klasör seçebilirsin.':exc.message);
      }
    }
    finally{
      if(catalogRequest===request){
        catalogRequest=null;
        updateControls();
        resultStatus();
      }
    }
  }

  async function run(message,action){
    if(busy)return;
    catalogRequest?.abort();
    catalogRequest=null;
    busy=true;
    status.textContent=message;
    error('');
    updateControls();
    try{await action();}
    catch(exc){error(exc.message);}
    finally{
      busy=false;
      updateControls();
      resultStatus();
    }
  }

  function showPage(focus=false){
    const rows=document.createDocumentFragment();
    let first=null;
    for(const entry of matches.slice(shown,shown+pageSize)){
      const row=entryRow(entry);
      first??=row.querySelector('button');
      rows.append(row);
    }
    shown=Math.min(shown+pageSize,matches.length);
    library.append(rows);
    more.hidden=shown>=matches.length;
    if(focus)first?.focus();
  }

  function render(){
    const query=searchKey(search.value);
    matches=query?entries.filter(entry=>entry.searchKey.includes(query)):entries;
    shown=0;
    library.replaceChildren();
    if(matches.length){
      showPage();
    }else{
      const empty=document.createElement('p');
      empty.className='library-empty';
      empty.textContent=query?'Aramayla eşleşen klasör veya kayıt yok.':'Bu klasörde uçuş kaydı yok.';
      library.append(empty);
      more.hidden=true;
    }
    library.parentElement.scrollTop=0;
    if(!busy&&!catalogRequest)resultStatus();
  }

  function applyCatalog(result){
    const nextSignature=JSON.stringify(result.entries);
    const changedDirectory=path!==result.path;
    path=result.path;
    canGoUp=result.can_go_up;
    updatePath(path);
    if(changedDirectory)search.value='';
    if(changedDirectory||nextSignature!==signature){
      signature=nextSignature;
      entries=result.entries.map(entry=>({...entry,searchKey:searchKey(entry.name)}));
      render();
    }else{
      for(const row of library.querySelectorAll('.library-item[data-path]:not(.library-folder)')){
        markCurrent(row,row.dataset.path===current());
      }
    }
  }

  function markCurrent(button,active){
    button.classList.toggle('active',active);
    if(active)button.setAttribute('aria-current','true');
    else button.removeAttribute('aria-current');
  }

  async function loadCatalog(signal=AbortSignal.timeout(5000)){
    applyCatalog(await api('/api/recordings?details=1',undefined,signal));
  }

  function refresh(){
    return browse('Kayıtlar yükleniyor…',loadCatalog);
  }

  function applyDirectory(result){
    if(result.cancelled)return;
    applyCatalog(result);
    if(path)try{localStorage.setItem(storageKey,path);}catch{}
  }

  function enterDirectory(payload){
    return browse('Klasör açılıyor…',async signal=>{
      applyDirectory(await api('/api/directory',{...payload,catalog:true},signal));
    });
  }

  function entryRow(entry){
    const folder=entry.kind==='folder';
    const row=document.createElement('div');
    row.className='library-row';
    const button=document.createElement('button');
    button.className=folder?'library-item library-folder':'library-item';
    button.dataset.path=entry.path;
    button.title=entry.path;
    const content=document.createElement('div');
    const title=document.createElement('strong'),subtitle=document.createElement('span');
    title.textContent=entry.name;
    content.append(title);
    if(!folder||entry.flights!==undefined){
      subtitle.textContent=folder?entry.flights+' uçuş':entry.files+' CSV';
      content.append(subtitle);
    }
    button.append(content);
    row.append(button);
    if(folder){
      button.onclick=()=>enterDirectory({path:entry.path});
      return row;
    }

    markCurrent(button,entry.path===current());
    if(entry.modified){
      const stamp=document.createElement('time'),date=new Date(entry.modified*1000);
      stamp.className='library-date';
      stamp.dateTime=date.toISOString();
      stamp.textContent=dateFormat.format(date);
      button.append(stamp);
    }
    button.onclick=()=>{
      if(catalogRequest)return;
      return run('Kayıt açılıyor…',async()=>{
        await api('/api/open',{id:entry.id});
        panel.open=false;
      });
    };
    const remove=document.createElement('button');
    remove.className='library-delete';
    remove.textContent='×';
    remove.title='Kaydı sil';
    remove.setAttribute('aria-label',entry.name+' kaydını sil');
    remove.onclick=()=>{
      const active=entry.path===current();
      if(busy||catalogRequest||!confirm(`"${entry.name}" kaydı diskten silinsin mi?${active?'\nBu kayıt şu an açık; görüntü silinen kayıtta kalır.':''}\nBu işlem geri alınamaz.`))return;
      run('Kayıt siliniyor…',async()=>{
        await api('/api/delete',{id:entry.id});
        await loadCatalog();
      });
    };
    row.append(remove);
    return row;
  }

  parent.onclick=()=>enterDirectory({up:true});
  picker.onclick=()=>run('Klasör seçiliyor…',async()=>{
    applyDirectory(await api('/api/choose-directory',{catalog:true}));
  });
  el('close-record-panel').onclick=()=>panel.open=false;
  reload.onclick=refresh;
  more.onclick=()=>showPage(true);
  search.oninput=render;
  try{indexedDB.deleteDatabase('bvrgym-recordings');}catch{}
  // Remember only the folder path.
  try{
    const remembered=localStorage.getItem(storageKey);
    if(remembered)browse('Klasör yükleniyor…',async signal=>{
      try{applyDirectory(await api('/api/directory',{path:remembered,catalog:true},signal));}
      catch(exc){
        signal.throwIfAborted();
        await loadCatalog(signal);
      }
    });
  }catch{}
  return {refresh:()=>catalogRequest||refresh(),open,updatePath:next=>{if(path===null)updatePath(next);}};
}
