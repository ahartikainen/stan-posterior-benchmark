(() => {
  const bundle = JSON.parse(document.getElementById('report-bundle').textContent);
  const host = document.getElementById('frame-host');
  const error = document.getElementById('report-error');
  let frame;
  function fail(e) { error.hidden = false; error.textContent = String(e.message || e); }
  function navigate(name) {
    if (!Object.hasOwn(bundle.pages, name)) return;
    const next = document.createElement('iframe');
    next.id = 'report-frame'; next.title = 'Stan benchmark ' + name;
    next.setAttribute('sandbox', 'allow-scripts allow-popups allow-popups-to-escape-sandbox');
    next.srcdoc = bundle.pages[name];
    frame = next;
    host.replaceChildren(next);
    document.querySelectorAll('[data-page]').forEach(b => {
      if (b.dataset.page === name) b.setAttribute('aria-current', 'page');
      else b.removeAttribute('aria-current');
    });
    error.hidden = true;
  }
  async function bytes(path) {
    if (!Object.hasOwn(bundle.files, path)) throw Error('Missing embedded file: ' + path);
    const raw = atob(bundle.files[path]);
    const packed = Uint8Array.from(raw, c => c.charCodeAt(0));
    return new Response(new Blob([packed]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
  }
  async function download(path) {
    const data = await bytes(path);
    const a = document.createElement('a');
    const url = URL.createObjectURL(new Blob([data], {type:'application/octet-stream'}));
    a.href = url; a.download = path.split('/').pop();
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  addEventListener('message', async event => {
    if (event.source !== frame?.contentWindow || !event.data) return;
    const m = event.data;
    if (m.stanbench === 'navigate') { navigate(m.page); return; }
    if (m.stanbench === 'download') { try { await download(m.path); } catch (e) { fail(e); } return; }
    if (m.stanbench !== 'read') return;
    try {
      const data = await bytes(m.path);
      if (event.source === frame.contentWindow) event.source.postMessage({stanbench:'response', id:m.id, bytes:data}, '*', [data]);
    } catch (e) {
      if (event.source === frame.contentWindow) event.source.postMessage({stanbench:'response', id:m.id, error:e.message}, '*');
    }
  });
  document.querySelectorAll('[data-page]').forEach(b => b.onclick = () => navigate(b.dataset.page));
  if (!('DecompressionStream' in window)) { fail(Error('This report requires a browser with gzip DecompressionStream support.')); return; }
  navigate('index.html');
})();
