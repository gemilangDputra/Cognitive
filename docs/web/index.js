// Daftar halaman: tambahkan [path dari root repo, judul] untuk dokumen baru.
const NAV = [["Project",[["",[["README.md","Readme"],["CHANGELOG.md","Changelog"],["LICENSE","License"]]]]],["Start here",[["",[["docs/index.md","Cognitive Documentation"],["docs/get-Started.md","Get Started"],["docs/INSTALL.md","Installation"],["docs/BUILD.md","Building Cognitive"]]]]],["Core",[["",[["docs/cognitive/index.md","Cognitive Core"],["docs/cognitive/autograd.md","Automatic Differentiation"],["docs/cognitive/backend.md","Backend Architecture"],["docs/cognitive/device.md","Device Management"],["docs/cognitive/eltwise.md","Element-wise Operations"],["docs/cognitive/errors.md","Errors and Logging"],["docs/cognitive/factory.md","Factories and Initialization"],["docs/cognitive/get-started.md","Core: Get Started"],["docs/cognitive/io.md","Tensor Input and Output"],["docs/cognitive/linalg.md","Linear Algebra"],["docs/cognitive/memory.md","Memory Management and Threading"],["docs/cognitive/opencl.md","OpenCL"],["docs/cognitive/reduction.md","Reductions"],["docs/cognitive/shape.md","Shape, Geometry and Views"],["docs/cognitive/tensor.md","Tensor"]]]]],["Learn",[["",[["docs/learn/index.md","Learn Module"],["docs/learn/classification.md","Classification"],["docs/learn/data.md","Data"],["docs/learn/regression.md","Regression"]]],["Activation",[["docs/learn/activation/index.md","Activation Functions"],["docs/learn/activation/gelu.md","GELU"],["docs/learn/activation/relu.md","ReLU"],["docs/learn/activation/sigmoid.md","Sigmoid"],["docs/learn/activation/softmax.md","Softmax"],["docs/learn/activation/softplus.md","Softplus"],["docs/learn/activation/tanh.md","Tanh"]]],["Functional",[["docs/learn/functional/index.md","Functional Operations"],["docs/learn/functional/attention.md","Attention"],["docs/learn/functional/batch-norm.md","Batch Normalization"],["docs/learn/functional/convolution.md","Convolution"],["docs/learn/functional/cosine-similarity.md","Cosine Similarity"],["docs/learn/functional/dropout.md","Dropout"],["docs/learn/functional/embedding.md","Embedding"],["docs/learn/functional/flatten.md","Flatten"],["docs/learn/functional/layer-norm.md","Layer Normalization"],["docs/learn/functional/pooling.md","Pooling"],["docs/learn/functional/positional.md","Positional Encoding and RoPE"],["docs/learn/functional/recurrent.md","RNN, LSTM and GRU"],["docs/learn/functional/transformer.md","Transformer"],["docs/learn/functional/transposed-convolution.md","Transposed and Pointwise Convolution"],["docs/learn/functional/unfold.md","Unfold and Fold"]]],["Loss",[["docs/learn/loss/index.md","Loss Functions"],["docs/learn/loss/binary-cross-entropy.md","Binary Cross-Entropy"],["docs/learn/loss/categorical-cross-entropy.md","Categorical Cross-Entropy"],["docs/learn/loss/contrastive.md","Contrastive Loss"],["docs/learn/loss/cosine-embedding.md","Cosine Embedding Loss"],["docs/learn/loss/focal.md","Focal Loss"],["docs/learn/loss/hinge.md","Hinge Loss"],["docs/learn/loss/huber.md","Huber Loss"],["docs/learn/loss/kl-divergence.md","KL Divergence"],["docs/learn/loss/log-cosh.md","Log-Cosh Loss"],["docs/learn/loss/mae.md","Mean Absolute Error"],["docs/learn/loss/mse.md","Mean Squared Error"],["docs/learn/loss/nll.md","Negative Log-Likelihood"],["docs/learn/loss/sparse-categorical-cross-entropy.md","Sparse Categorical Cross-Entropy"]]],["Nn",[["docs/learn/nn/container.md","Containers"],["docs/learn/nn/layer.md","Layers"],["docs/learn/nn/trainer.md","Trainer"]]],["Optimizer",[["docs/learn/optimizer/index.md","Optimizers"],["docs/learn/optimizer/adam.md","Adam and AdamW"],["docs/learn/optimizer/rmsprop.md","RMSprop"],["docs/learn/optimizer/sgd.md","SGD"]]],["Text",[["docs/learn/text/tokenizer.md","Tokenizer"],["docs/learn/text/tokenizer_engine.md","Tokenizer Engines"],["docs/learn/text/vocabulary.md","Vocabulary"]]]]],["Vision",[["",[["docs/vision/index.md","Vision Module"],["docs/vision/image.md","Image"],["docs/vision/io.md","Image Input and Output"],["docs/vision/opencl.md","OpenCL Images"],["docs/vision/video.md","Video"]]],["Image processing",[["docs/vision/image_processing/blur.md","Blur"],["docs/vision/image_processing/color.md","Color and Intensity"],["docs/vision/image_processing/edge.md","Edge Detection and Derivatives"],["docs/vision/image_processing/feature.md","Feature Detection"],["docs/vision/image_processing/filter.md","Linear Filtering"],["docs/vision/image_processing/geometry.md","Geometric Transforms"],["docs/vision/image_processing/morphology.md","Morphology"],["docs/vision/image_processing/segmentation.md","Segmentation"]]]]],["Wave",[["",[["docs/wave/index.md","Wave Module"],["docs/wave/codec.md","Audio Codec"],["docs/wave/generation.md","Signal Generation"],["docs/wave/processing.md","Signal Processing"],["docs/wave/signal.md","Signal"]]]]]];
// Sumber dokumen: repo GitHub. Ganti REPO / BRANCH di sini bila pindah.
const REPO = 'gemilangDputra/Cognitive', BRANCH = 'main';
const ROOT = `https://raw.githubusercontent.com/${REPO}/${BRANCH}/`;
const BLOB = `https://github.com/${REPO}/blob/${BRANCH}/`;
const $ = id => document.getElementById(id);
const [layout, sidebar, canvas, doc, search] = ['layout', 'sidebar', 'canvas', 'doc', 'search'].map($);
const mobile = matchMedia('(max-width: 860px)');
const cache = new Map();
const pages = NAV.flatMap(([, subs]) => subs.flatMap(([, list]) => list));
let current = '', ticket = 0, searchTicket = 0;

const load = path => {
  if (!cache.has(path)) {
    cache.set(path, fetch(new URL(path, ROOT)).then(r => {
      if (!r.ok) throw new Error(r.status);
      return r.text();
    }).catch(e => { cache.delete(path); throw e; }));
  }
  return cache.get(path);
};
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};
const observer = root => new IntersectionObserver((entries, o) => {
  for (const e of entries) if (e.isIntersecting) { e.target.classList.add('in'); o.unobserve(e.target); }
}, { root });
const sideSeen = observer(sidebar), docSeen = observer(canvas);

const link = ([path, title], snippet) => {
  const a = el('a', { href: '#/' + path, className: 'reveal' }, title);
  a.dataset.path = path;
  if (snippet !== undefined) a.append(el('small', {}, `${path}: ${snippet}`));
  return a;
};
function markCurrent() {
  sidebar.querySelectorAll('a').forEach(a => {
    if (a.dataset.path === current) {
      a.setAttribute('aria-current', 'page');
      const group = a.closest('details');
      if (group) group.open = true;
    } else a.removeAttribute('aria-current');
  });
}
function drawSidebar(results) {
  sideSeen.disconnect();
  if (results) {
    sidebar.replaceChildren(...(results.length
      ? results.map(([page, snippet]) => link(page, snippet))
      : [el('p', { className: 'empty' }, 'No pages match. Try a shorter word or a function name.')]));
  } else {
    sidebar.replaceChildren(...NAV.map(([group, subs], i) =>
      el('details', { open: i < 2 }, el('summary', {}, group),
        ...subs.flatMap(([name, list]) => [...(name ? [el('h3', {}, name)] : []), ...list.map(p => link(p))]))));
  }
  sidebar.querySelectorAll('.reveal').forEach(n => sideSeen.observe(n));
  markCurrent();
}

async function runSearch() {
  const mine = ++searchTicket;
  const terms = search.value.toLowerCase().split(/\s+/).filter(Boolean);
  if (!terms.length) return drawSidebar();
  const found = await Promise.all(pages.map(async page => {
    const text = await load(page[0]).catch(() => '');
    const all = `${page[0]} ${page[1]} ${text}`.toLowerCase();
    if (!terms.every(t => all.includes(t))) return null;
    const at = Math.max(text.toLowerCase().indexOf(terms[0]), 0);
    const titleHit = terms.some(t => page[1].toLowerCase().includes(t)) ? 1 : 0;
    return [page, text.slice(Math.max(at - 20, 0), at + 60).replace(/\s+/g, ' '), titleHit];
  }));
  if (mine !== searchTicket) return;
  drawSidebar(found.filter(Boolean).sort((a, b) => b[2] - a[2]));
  sidebar.scrollTop = 0;
}

const slug = s => s.trim().toLowerCase().replace(/[^\p{L}\p{N}_\- ]/gu, '').replace(/ /g, '-');

async function route() {
  const mine = ++ticket;
  const [path, anchor] = (decodeURIComponent(location.hash.slice(2)) || 'README.md').split('::');
  let text, failed = false;
  try {
    // hanya file di dalam repo
    if (/^([a-z]+:|\/)|\.\./i.test(path)) throw new Error('path');
    text = await load(path);
  } catch {
    failed = true;
    const safe = path.replace(/[`()\s]/g, '');
    text = `# Page not found\n\n\`${safe}\` could not be loaded. Check your connection, pick another page, or [open it on GitHub](${BLOB}${safe}).`;
  }
  if (mine !== ticket) return;
  current = path;
  const html = path.endsWith('.md') || failed
    ? marked.parse(text)
    : el('pre', {}, el('code', {}, text)).outerHTML;
  docSeen.disconnect();
  const body = DOMPurify.sanitize(html, { RETURN_DOM_FRAGMENT: true });
  // gambar dengan path relatif diambil dari GitHub, sebelum masuk ke halaman
  body.querySelectorAll('img[src], source[src], video[src]').forEach(m => {
    const src = m.getAttribute('src');
    if (!/^([a-z]+:|\/\/)/i.test(src)) m.setAttribute('src', new URL(src.replace(/^\//, ''), new URL(path, ROOT)).href);
  });
  doc.replaceChildren(body);

  const used = {};
  doc.querySelectorAll('h1,h2,h3,h4').forEach(h => {
    const id = slug(h.textContent), n = used[id] = (used[id] ?? -1) + 1;
    h.id = n ? `${id}-${n}` : id;
  });
  doc.querySelectorAll('a[href]').forEach(a => {
    let href = a.getAttribute('href');
    // link blob GitHub ke file .md repo ini dibuka di dalam web docs
    if (href.startsWith(BLOB) && /\.md(#|$)/i.test(href)) href = '/' + href.slice(BLOB.length);
    if (/^[a-z]+:/i.test(href)) { a.target = '_blank'; a.rel = 'noopener'; return; }
    const url = new URL(href, 'http://repo/' + path);
    a.setAttribute('href', `#/${url.pathname.slice(1)}${url.hash ? '::' + url.hash.slice(1) : ''}`);
  });
  [...doc.children].forEach(n => { n.classList.add('mask'); docSeen.observe(n); });
  document.title = `${doc.querySelector('h1')?.textContent ?? path} | Cognitive`;
  markCurrent();
  const target = anchor && doc.querySelector('#' + CSS.escape(anchor));
  if (target) target.scrollIntoView(); else canvas.scrollTop = 0;
  if (mobile.matches) layout.classList.remove('open');
}

$('menu').onclick = () => layout.classList.toggle(mobile.matches ? 'open' : 'collapsed');
$('backdrop').onclick = () => layout.classList.remove('open');
addEventListener('keydown', e => { if (e.key === 'Escape') layout.classList.remove('open'); });
sidebar.addEventListener('click', e => { if (e.target.closest('a') && mobile.matches) layout.classList.remove('open'); });
canvas.addEventListener('scroll', () => $('navbar').classList.toggle('scrolled', canvas.scrollTop > 4), { passive: true });
search.addEventListener('input', () => {
  if (mobile.matches) layout.classList.toggle('open', !!search.value);
  else layout.classList.remove('collapsed');
  runSearch();
});

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  $('theme').firstElementChild.textContent = theme === 'dark' ? 'light_mode' : 'dark_mode';
  try { localStorage.setItem('theme', theme); } catch {}
}
$('theme').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
let saved;
try { saved = localStorage.getItem('theme'); } catch {}
setTheme(saved || 'dark');

drawSidebar();
addEventListener('hashchange', route);
route();
