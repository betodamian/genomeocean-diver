// GenomeOcean Diver — frontend wiring.

const els = {
  input: document.getElementById('seq-input'),
  submit: document.getElementById('submit-btn'),
  example: document.getElementById('example-btn'),
  generate: document.getElementById('generate-toggle'),
  status: document.getElementById('status'),
  details: document.getElementById('details'),
  health: document.getElementById('health'),
};

// Famous lacZα fragment — a real coding sequence, good for demoing ORF detection.
const EXAMPLE =
  'ATGACCATGATTACGGATTCACTGGCCGTCGTTTTACAACGTCGTGACTGGGAAAACCCTGGCGTTACCCAACTTAATCGCC' +
  'TTGCAGCACATCCCCCTTTCGCCAGCTGGCGTAATAGCGAAGAGGCCCGCACCGATCGCCCTTCCCAACAGTTGCGCAGCCTG' +
  'AATGGCGAATGGCGCTTTGCCTGGTTTCCGGCACCAGAAGCGGTGCCGGAAAGCTGGCTGGAGTGCGATCTTCCTGAGGCCGA' +
  'TACTGTCGTCGTCCCCTCAAACTGGCAGATGCACGGTTACGATGCGCCCATCTACACCAACGTAACCTATCCCATTACGGTCA';

let current = null;       // last analysis result

const esc = (s) => String(s ?? '').replace(/[&<>"]/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

// ---------------------------------------------------------------------------
// Health badge
// ---------------------------------------------------------------------------
async function loadHealth() {
  try {
    const r = await fetch('/api/health');
    const h = await r.json();
    let llm;
    if (h.llm_provider && h.llm_provider !== 'none') {
      const name = h.llm_provider.charAt(0).toUpperCase() + h.llm_provider.slice(1);
      llm = `<span class="text-teal-400">Annotations: ${esc(name)} (${esc(h.llm_model)})</span>`;
    } else {
      llm = '<span class="text-amber-400">Annotations: rule-based (set GEMINI_API_KEY for free LLM)</span>';
    }
    const model = h.real_genomeocean_model
      ? 'GenomeOcean model: on'
      : 'DNA completion: heuristic';
    els.health.innerHTML = `${llm}<br>${esc(model)}`;
  } catch {
    els.health.textContent = '';
  }
}

// ---------------------------------------------------------------------------
// Loading state
// ---------------------------------------------------------------------------
function setLoading(on) {
  if (on) {
    els.submit.disabled = true;
    els.submit.innerHTML = '<span class="spinner"></span> Diving…';
    els.details.innerHTML = `
      <div class="bg-slate-900 border border-slate-800 rounded-xl p-12 flex flex-col items-center justify-center gap-4">
        <span class="spinner-lg"></span>
        <div class="text-slate-300 text-sm">Diving… running GenomeOcean + analysis</div>
        <div class="text-slate-600 text-xs">The first run with the real model takes a few seconds to load it.</div>
      </div>`;
  } else {
    els.submit.disabled = false;
    els.submit.innerHTML = 'Submit &amp; Dive';
  }
}

// ---------------------------------------------------------------------------
// Submit
// ---------------------------------------------------------------------------
async function submit() {
  const sequence = els.input.value.trim();
  if (!sequence) {
    els.status.textContent = 'Enter a DNA sequence first.';
    return;
  }
  els.status.textContent = '';
  setLoading(true);

  try {
    const res = await fetch('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ sequence, generate: els.generate.checked }),
    });
    const data = await res.json();
    if (!res.ok) {
      els.details.innerHTML = errorCard(data.error || 'Analysis failed.');
      return;
    }
    current = data;
    renderResult(data);
  } catch (e) {
    els.details.innerHTML = errorCard(String(e));
  } finally {
    setLoading(false);
  }
}

function errorCard(msg) {
  return `<div class="bg-rose-950/40 border border-rose-800 rounded-xl p-4 text-rose-200 text-sm">
    ${esc(msg)}</div>`;
}

// ---------------------------------------------------------------------------
// Render
// ---------------------------------------------------------------------------
function renderResult(data) {
  els.details.innerHTML = `
    <div class="flex items-center justify-between mb-3">
      <div class="text-sm text-slate-400">Results</div>
      <button id="copy-report"
        class="text-sm bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 px-3 py-1.5 rounded-lg transition inline-flex items-center gap-1.5">
        📋 Copy full report
      </button>
    </div>
    <div class="grid lg:grid-cols-2 gap-4 items-start">
      <div class="lg:col-span-2">${annotationCard(data)}</div>
      <div class="lg:col-span-2">${overviewCard(data)}</div>
      ${compositionOriginCard(data)}
      ${relatednessCard(data)}
      ${regionListCard(data)}
      ${regionDetailCard(null, data)}
      <div class="lg:col-span-2">${sequenceCard(data)}</div>
      <div class="lg:col-span-2">${glossaryCard(data)}</div>
    </div>`;

  wireRegionRows();
  wireCopyButton();
}

function badge(text, cls) {
  return `<span class="inline-block text-[11px] px-2 py-0.5 rounded ${cls}">${esc(text)}</span>`;
}

function annotationCard(data) {
  const a = data.annotation;
  const sourceBadge = (a.provider && a.provider !== 'none')
    ? badge(a.source, 'bg-teal-500/20 text-teal-300')
    : badge('rule-based fallback', 'bg-amber-500/20 text-amber-300');

  return `
  <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <div class="flex items-start justify-between gap-3">
      <h2 class="text-lg font-semibold text-white">${esc(a.headline)}</h2>
      ${sourceBadge}
    </div>
    <p class="text-sm text-slate-300 mt-2 leading-relaxed">${esc(a.summary)}</p>
    <div class="mt-3 grid sm:grid-cols-2 gap-3 text-sm">
      <div class="bg-slate-950/60 rounded-lg p-3">
        <div class="text-slate-400 text-xs uppercase tracking-wide mb-1">Likely origin</div>
        <div class="text-slate-200">${esc(a.likely_origin)}</div>
        <div class="text-slate-400 text-xs mt-1">${esc(a.origin_reasoning)}</div>
      </div>
      <div class="bg-slate-950/60 rounded-lg p-3">
        <div class="text-slate-400 text-xs uppercase tracking-wide mb-1">What this can &amp; can't say</div>
        <div class="text-slate-300 text-xs leading-relaxed">${esc(a.caveats)}</div>
      </div>
    </div>
  </div>`;
}

function overviewCard(data) {
  const c = data.composition;
  const s = data.stats;
  const bc = c.base_counts;
  const total = c.length_bp || 1;
  const bar = (b, color) => {
    const pct = ((bc[b] / total) * 100).toFixed(1);
    return `<div class="flex items-center gap-2 text-xs">
      <span class="w-4 font-mono text-slate-400">${b}</span>
      <div class="flex-1 bg-slate-800 rounded h-2 overflow-hidden">
        <div class="h-full" style="width:${pct}%;background:${color}"></div>
      </div>
      <span class="w-10 text-right text-slate-400">${pct}%</span>
    </div>`;
  };
  const stat = (label, val) =>
    `<div><div class="text-xs text-slate-500">${esc(label)}</div>
     <div class="text-slate-100 font-semibold">${esc(val)}</div></div>`;

  return `
  <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <h3 class="text-sm font-semibold text-slate-300 mb-3">Overview</h3>
    <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
      ${stat('Your DNA', c.input_length_bp + ' bp')}
      ${stat('Model-added', c.generated_length_bp + ' bp')}
      ${stat('GC content', (c.gc_content * 100).toFixed(1) + '%')}
      ${stat('Predicted genes', s.num_predicted_genes)}
    </div>
    <div class="space-y-1.5">
      ${bar('A', '#34d399')}${bar('C', '#60a5fa')}${bar('G', '#fbbf24')}${bar('T', '#f87171')}
    </div>
    <div class="text-xs text-slate-500 mt-3">
      DNA completion method: <span class="text-slate-400">${esc(data.completion.method)}</span>
    </div>
  </div>`;
}

function regionTypeBadge(type) {
  if (type.includes('CDS')) return badge('CDS / gene', 'bg-teal-500/20 text-teal-300');
  return badge('intergenic', 'bg-slate-600/40 text-slate-300');
}

function regionListCard(data) {
  const rows = data.regions.map((r) => {
    const swatch = `<span class="inline-block w-3 h-3 rounded-sm ${r.in_generated ? 'opacity-50' : ''}"
      style="background:${r.color}"></span>`;
    const strand = r.strand ? `<span class="text-slate-500">${esc(r.strand)} strand</span>` : '';
    const genTag = r.in_generated ? badge('model-added', 'bg-indigo-500/20 text-indigo-300') : '';
    return `
    <div class="region-row border border-slate-800 rounded-lg p-2.5 flex items-center gap-3"
         data-region="${esc(r.id)}">
      ${swatch}
      <div class="flex-1 min-w-0">
        <div class="text-sm text-slate-200 truncate">${esc(r.label)}</div>
        <div class="text-xs text-slate-500">
          ${r.start}–${r.end} bp · ${r.end - r.start} bp ${strand}
        </div>
      </div>
      ${genTag}
      ${regionTypeBadge(r.type)}
    </div>`;
  }).join('');

  return `
  <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <h3 class="text-sm font-semibold text-slate-300 mb-3">Regions
      <span class="text-slate-500 font-normal">(click to inspect)</span></h3>
    <div class="space-y-2 max-h-80 overflow-y-auto thin-scroll pr-1">${rows}</div>
  </div>`;
}

function regionDetailCard(regionId, data) {
  const inner = regionDetailInner(regionId, data);
  return `<div id="region-detail" class="bg-slate-900 border border-slate-800 rounded-xl p-5">${inner}</div>`;
}

function regionDetailInner(regionId, data) {
  if (!regionId) {
    return `<div class="text-sm text-slate-500">Select a region on the left to see its details and predicted protein here.</div>`;
  }
  const r = data.regions.find((x) => x.id === regionId);
  if (!r) return '';
  const note = (data.annotation.region_notes || []).find((n) => n.region_id === regionId);
  const d = r.details || {};

  const noteBlock = note ? `
    <div class="bg-slate-950/60 rounded-lg p-3 mt-3 text-sm">
      <div class="text-slate-200">${esc(note.plain_summary)}</div>
      <div class="text-xs text-slate-400 mt-1">
        Likely: <span class="text-slate-300">${esc(note.likely_function)}</span>
        · confidence ${esc(note.confidence)}
      </div>
    </div>` : '';

  const proteinBlock = r.protein ? `
    <div class="mt-3">
      <div class="text-xs text-slate-500 mb-1">Predicted protein (${r.length_aa} amino acids)</div>
      <div class="mono-block text-xs text-emerald-300 bg-slate-950 rounded-lg p-2 max-h-28 overflow-y-auto thin-scroll">
        ${esc(r.protein)}</div>
    </div>` : '';

  const kv = (k, v) => v === undefined || v === null || v === ''
    ? '' : `<div><span class="text-slate-500">${esc(k)}:</span> <span class="text-slate-300">${esc(v)}</span></div>`;

  return `
    <div class="flex items-center gap-2 mb-1">
      <span class="inline-block w-3 h-3 rounded-sm" style="background:${r.color}"></span>
      <h3 class="text-sm font-semibold text-white">${esc(r.label)}</h3>
    </div>
    <div class="grid grid-cols-2 gap-x-4 gap-y-1 text-xs mt-2">
      ${kv('Position', `${r.start}–${r.end} bp`)}
      ${kv('Length', `${r.end - r.start} bp`)}
      ${kv('Strand', r.strand || 'n/a')}
      ${kv('GC content', d.gc_content !== undefined ? (d.gc_content * 100).toFixed(1) + '%' : '')}
      ${kv('Start codon', d.start_codon)}
      ${kv('Stop codon', d.stop_codon)}
      ${kv('First amino acid', d.first_amino_acid)}
      ${kv('In model-added region', r.in_generated ? 'yes' : 'no')}
    </div>
    ${noteBlock}
    ${proteinBlock}`;
}

function compositionOriginCard(data) {
  const eo = data.composition_origin;
  if (!eo) {
    return `
    <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
      <h3 class="text-sm font-semibold text-slate-300 mb-1">Origin by composition</h3>
      <p class="text-xs text-slate-500">Unavailable — the tetranucleotide reference panel
      hasn't been built. Run <span class="font-mono">scripts/build_tnf_reference.py</span>.</p>
    </div>`;
  }
  const rows = eo.matches.slice(0, 6).map((m) => {
    const pct = (m.probability * 100).toFixed(0);
    return `<div class="text-xs">
      <div class="flex justify-between mb-0.5">
        <span class="text-slate-300">${esc(m.name)} <span class="text-slate-500">· ${esc(m.group)}</span></span>
        <span class="text-slate-400">${pct}%</span>
      </div>
      <div class="bg-slate-800 rounded h-1.5 overflow-hidden">
        <div class="h-full bg-fuchsia-500" style="width:${pct}%"></div>
      </div>
    </div>`;
  }).join('');
  return `
  <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <div class="flex items-center justify-between">
      <h3 class="text-sm font-semibold text-slate-300">Origin by composition (tetranucleotide)</h3>
      ${badge('k-mer classifier', 'bg-fuchsia-500/20 text-fuchsia-300')}
    </div>
    <p class="text-xs text-slate-500 mt-1 mb-3">
      Tetranucleotide-frequency classifier — which of ${eo.n_reference_organisms} reference
      organisms the input most resembles by 4-mer composition. The standard method for
      short DNA; does not use the GenomeOcean model.
    </p>
    <div class="space-y-2">${rows}</div>
  </div>`;
}

function relatednessCard(data) {
  const rel = data.relatedness;
  const rows = rel.matches.slice(0, 6).map((m) => {
    const pct = (m.similarity * 100).toFixed(0);
    return `<div class="text-xs">
      <div class="flex justify-between mb-0.5">
        <span class="text-slate-300">${esc(m.name)} <span class="text-slate-500">· ${esc(m.group)}</span></span>
        <span class="text-slate-400">${pct}%</span>
      </div>
      <div class="bg-slate-800 rounded h-1.5 overflow-hidden">
        <div class="h-full bg-cyan-500" style="width:${pct}%"></div>
      </div>
    </div>`;
  }).join('');

  const llmNotes = (data.annotation.relatedness_notes || []).map((n) =>
    `<li><span class="text-slate-300">${esc(n.organism)}:</span> ${esc(n.relationship)}</li>`).join('');

  return `
  <div class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <h3 class="text-sm font-semibold text-slate-300 mb-1">Related genomes (by GC content)</h3>
    <p class="text-xs text-slate-500 mb-3">${esc(rel.method)}.</p>
    <div class="space-y-2">${rows}</div>
    ${llmNotes ? `<ul class="mt-3 text-xs text-slate-400 space-y-1 list-disc pl-4">${llmNotes}</ul>` : ''}
  </div>`;
}

function sequenceCard(data) {
  const input = data.input.sequence;
  const gen = data.completion.generated;
  return `
  <details class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <summary class="text-sm font-semibold text-slate-300 flex items-center justify-between">
      <span>Full sequence</span>
      <span class="text-xs text-slate-500">click to expand</span>
    </summary>
    <div class="mono-block text-xs mt-3 bg-slate-950 rounded-lg p-3 max-h-48 overflow-y-auto thin-scroll">
      <span class="text-teal-200">${esc(input)}</span><span class="text-indigo-300">${esc(gen)}</span>
    </div>
    <div class="text-xs text-slate-500 mt-2">
      <span class="text-teal-200">teal</span> = your input ·
      <span class="text-indigo-300">indigo</span> = model-completed continuation
    </div>
  </details>`;
}

function glossaryCard(data) {
  const terms = (data.annotation.glossary || []).map((g) =>
    `<div><dt class="text-slate-200 text-sm font-medium">${esc(g.term)}</dt>
     <dd class="text-slate-400 text-xs mb-2">${esc(g.definition)}</dd></div>`).join('');
  if (!terms) return '';
  return `
  <details class="bg-slate-900 border border-slate-800 rounded-xl p-5">
    <summary class="text-sm font-semibold text-slate-300">Glossary</summary>
    <dl class="mt-3">${terms}</dl>
  </details>`;
}

// ---------------------------------------------------------------------------
// Region selection
// ---------------------------------------------------------------------------
function wireRegionRows() {
  document.querySelectorAll('.region-row').forEach((row) => {
    row.addEventListener('click', () => select(row.dataset.region));
  });
}

function select(regionId) {
  document.querySelectorAll('.region-row').forEach((row) => {
    row.classList.toggle('selected', row.dataset.region === regionId);
  });
  const detail = document.getElementById('region-detail');
  if (detail && current) {
    detail.innerHTML = regionDetailInner(regionId, current);
  }
}

// ---------------------------------------------------------------------------
// Copy full report
// ---------------------------------------------------------------------------
function buildReport(d) {
  const L = [];
  const push = (...x) => L.push(...x);
  const pct = (v) => (v * 100).toFixed(1) + '%';

  push('GENOMEOCEAN DIVER — ANALYSIS REPORT');
  push('='.repeat(40), '');

  push('INPUT');
  push(`  Length: ${d.input.length} bp`);
  if (d.input.chars_removed) push(`  (${d.input.chars_removed} non-ACGT characters ignored)`);
  push(`  Sequence: ${d.input.sequence}`, '');

  push('DNA COMPLETION (model "dive forward")');
  push(`  Method: ${d.completion.method}`);
  push(`  Generated: ${d.completion.generated_length} bp`);
  if (d.completion.generated) push(`  Generated sequence: ${d.completion.generated}`);
  push(`  Full length (input + generated): ${d.composition.length_bp} bp`, '');

  push('COMPOSITION');
  push(`  GC content: ${pct(d.composition.gc_content)}`);
  const bc = d.composition.base_counts;
  push(`  Base counts: A=${bc.A} C=${bc.C} G=${bc.G} T=${bc.T}`);
  push(`  Predicted genes: ${d.stats.num_predicted_genes}`);
  push(`  Coding density: ${pct(d.stats.coding_density)}`, '');

  push('PREDICTED REGIONS');
  d.regions.forEach((r) => {
    push(`  [${r.id}] ${r.type} | ${r.start}-${r.end} bp | ${r.strand || 'n/a'} strand`
      + (r.in_generated ? ' | MODEL-ADDED' : ''));
    const dd = r.details || {};
    const bits = [];
    if (dd.gc_content !== undefined) bits.push(`GC ${pct(dd.gc_content)}`);
    if (dd.start_codon) bits.push(`start ${dd.start_codon}`);
    if (dd.stop_codon) bits.push(`stop ${dd.stop_codon}`);
    if (bits.length) push(`      ${bits.join(', ')}`);
    if (r.protein) push(`      protein (${r.length_aa} aa): ${r.protein}`);
    const note = (d.annotation.region_notes || []).find((n) => n.region_id === r.id);
    if (note) push(`      note: ${note.plain_summary} [${note.likely_function}, confidence ${note.confidence}]`);
  });
  push('');

  if (d.composition_origin) {
    push('ORIGIN — tetranucleotide composition (k-mer classifier, not the GenomeOcean model)');
    push(`  method: ${d.composition_origin.method}`);
    d.composition_origin.matches.slice(0, 5).forEach((m) =>
      push(`  ${pct(m.probability)}  ${m.name} (${m.group})`));
    push('');
  }

  push('ORIGIN — GC-content proximity (coarse)');
  d.relatedness.matches.slice(0, 5).forEach((m) =>
    push(`  ${pct(m.similarity)}  ${m.name} (${m.group})`));
  push('');

  const a = d.annotation;
  push(`ANNOTATION (source: ${a.source})`);
  push(`  Headline: ${a.headline}`);
  push(`  Summary: ${a.summary}`);
  push(`  Likely origin: ${a.likely_origin}`);
  push(`  Reasoning: ${a.origin_reasoning}`);
  if (a.relatedness_notes && a.relatedness_notes.length) {
    push('  Relatedness notes:');
    a.relatedness_notes.forEach((n) => push(`    - ${n.organism}: ${n.relationship}`));
  }
  push(`  Caveats: ${a.caveats}`, '');
  push('Generated by GenomeOcean Diver.');
  return L.join('\n');
}

async function copyReport() {
  if (!current) return;
  const text = buildReport(current);
  const btn = document.getElementById('copy-report');
  let ok = true;
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    try {
      const ta = document.createElement('textarea');
      ta.value = text;
      ta.style.position = 'fixed';
      ta.style.opacity = '0';
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
    } catch {
      ok = false;
    }
  }
  if (btn) {
    const orig = btn.innerHTML;
    btn.innerHTML = ok ? '✓ Copied!' : '✗ Copy failed';
    setTimeout(() => { btn.innerHTML = orig; }, 1500);
  }
}

function wireCopyButton() {
  const b = document.getElementById('copy-report');
  if (b) b.addEventListener('click', copyReport);
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------
els.submit.addEventListener('click', submit);
els.example.addEventListener('click', () => { els.input.value = EXAMPLE; });
els.input.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') submit();
});
loadHealth();
