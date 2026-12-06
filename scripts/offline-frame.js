// The offline frame is sandboxed. Request only embedded report files from its parent.
(() => {
  let sequence = 0;
  const pending = new Map();
  const send = (kind, extra) => parent.postMessage({stanbench: kind, ...extra}, '*');
  addEventListener('message', event => {
    if (event.source !== parent || event.data?.stanbench !== 'response') return;
    const {id, bytes, error} = event.data;
    const p = pending.get(id);
    if (!p) return;
    pending.delete(id);
    if (error) p.reject(Error(error)); else p.resolve(new Response(bytes));
  });
  window.fetch = url => new Promise((resolve, reject) => {
    if (typeof url !== 'string' || !url.startsWith('data/')) {
      reject(Error('Offline report: external fetch disabled')); return;
    }
    const id = ++sequence;
    pending.set(id, {resolve, reject});
    send('read', {id, path: url});
  });
  document.addEventListener('click', event => {
    const a = event.target.closest('a[href]');
    if (!a) return;
    const href = a.getAttribute('href');
    if (href.startsWith('data/')) {
      event.preventDefault(); send('download', {path: href});
    } else if (['index.html', 'plots.html', 'methodology.html'].includes(href)) {
      event.preventDefault(); send('navigate', {page: href});
    } else if (/^https?:\/\//i.test(href)) {
      a.target = '_blank'; a.rel = 'noopener noreferrer';
    }
  });
})();
