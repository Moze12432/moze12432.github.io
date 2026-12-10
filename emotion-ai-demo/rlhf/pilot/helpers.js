const sleep=ms=>new Promise(r=>setTimeout(r,ms));
window.__ask=async function(q,timeoutMs=110000){
 for(let i=0;i<60&&!document.querySelector('[data-testid="stChatInputTextArea"]');i++) await sleep(500);
 await sleep(1500);
 const ta=document.querySelector('[data-testid="stChatInputTextArea"]');
 const set=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set;
 ta.focus(); set.call(ta,q); ta.dispatchEvent(new Event('input',{bubbles:true})); await sleep(400);
 document.querySelector('[data-testid="stChatInputSubmitButton"]').click();
 const t0=Date.now(); let done=false;
 while(Date.now()-t0<timeoutMs){ await sleep(1500); const m=[...document.querySelectorAll('[data-testid="stChatMessage"]')]; if(m.length>=2&&m[m.length-1].querySelector('[data-testid="stFeedback"]')){done=true;break;} }
 return {done,secs:Math.round((Date.now()-t0)/1000)};
};
window.__extract=function(){
 const ms=[...document.querySelectorAll('[data-testid="stChatMessage"]')]; const m=ms[ms.length-1];
 const md=[...m.querySelectorAll('[data-testid="stMarkdownContainer"]')].filter(e=>!e.closest('[data-testid="stExpander"]')&&!e.closest('[data-testid="stFeedback"]'));
 const txt=md.map(e=>{const c=e.cloneNode(true);c.querySelectorAll('.katex-mathml').forEach(x=>x.remove());return c.innerText;}).join('\n\n');
 return {n:ms.length,thought:[...m.querySelectorAll('[data-testid="stExpander"]')].map(e=>e.innerText.split('\n').filter(Boolean).slice(0,2).join(' ')).join(' | '),
  links:[...m.querySelectorAll('a')].filter(a=>!a.closest('[data-testid="stExpander"]')&&!a.href.includes('streamlit.app')).map(a=>a.href).slice(0,8),
  katex:m.querySelectorAll('.katex').length,rawhtml:/<\/?(ul|li|br|div|p)>/i.test(txt),text:txt};
};
window.__rate=async function(up,reasons=[],comment=""){
 const last=()=>[...document.querySelectorAll('[data-testid="stChatMessage"]')].pop();
 [...last().querySelectorAll('button')].find(b=>b.getAttribute('aria-label')===(up?'Thumbs up':'Thumbs down')).click();
 if(up){await sleep(2500);return {ok:true};}
 for(let i=0;i<30;i++){await sleep(500); if([...document.querySelectorAll('button')].some(b=>b.innerText.trim()==='Send feedback')) break;}
 for(const r of reasons){const b=[...document.querySelectorAll('button')].find(b=>b.innerText.trim()===r); if(b){b.click(); await sleep(1200);}}
 const inp=[...document.querySelectorAll('input[type="text"]')].find(i=>(i.placeholder||'').includes('should have checked'));
 if(inp&&comment){const s=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set; inp.focus(); s.call(inp,comment); inp.dispatchEvent(new Event('input',{bubbles:true})); await sleep(300); inp.dispatchEvent(new KeyboardEvent('keydown',{key:'Enter',code:'Enter',keyCode:13,bubbles:true})); await sleep(1500);}
 const send=[...document.querySelectorAll('button')].find(b=>b.innerText.trim()==='Send feedback'); if(send) send.click();
 for(let i=0;i<12;i++){await sleep(1000); if(![...document.querySelectorAll('button')].some(b=>b.innerText.trim()==='Send feedback')) return {ok:true};}
 return {ok:false};
};
