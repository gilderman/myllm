const BLURB = {
  intro: "The path through the model, the words on the pictures, and the sizes of this one.",
  lesson: "A fixed example for each operation, with numbers you can follow by hand.",
  forward: "This model's actual tensors on your text. Eight tokens at most.",
  train: "Each step trains six rows: aaaaaaa, bbbbbbb, and the same pattern for c through f. The picture follows the a row. The sampler is not part of training.",
  generate: "Tokens are drawn one at a time. The cache keeps keys and values it already computed.",
  flow: "Type a short input. The model writes one new token per pass, up to 4, and each step shows the tensors that go in and come out.",
};

const state = {
  mode: "intro",
  catalog: [],
  weights: [],
  paramCount: 116,
  config: null,
  vocab: [],
  lesson: null,
  forward: null,
  train: null,
  generate: null,
  frame: 0,
  moduleIndex: 0,
  token: 2,
  head: 0,
  unit: 0,
  keyIndex: 0,
  temperature: 1,
  tempKey: "",
  genTemp: 0.8,
  text: "aaa",
  lossHistory: [],
  step: 0,
  busy: false,
  playing: false,
  showMath: "",
  mathStep: "",
  error: "",
  flow: null,
  flowText: "",
  flowFrame: 0,
  flowStep: 0,
  flowPhase: 0,
  flowPlaying: false,
  flowTimer: 0,
};

const $ = (id) => document.getElementById(id);

function events() {
  if (state.mode === "lesson") return state.lesson?.events || [];
  if (state.mode === "generate") return state.generate?.frames?.[state.frame]?.events || [];
  if (state.mode === "flow") return state.flow?.frames?.[state.flowFrame]?.events || [];
  if (state.mode === "forward") return state.forward?.events || [];
  if (state.mode === "train") return state.train?.events || [];
  return [];
}

function current() {
  const spec = state.catalog[state.moduleIndex];
  if (!spec) return null;
  const found = events().find((event) => event.module === spec.module);
  if (found) return found;
  const ran = events().length > 0;
  let missing = "This run does not use this module.";
  if (!ran && state.mode === "forward") missing = "Run a forward pass. The tensors from your text will land here.";
  if (!ran && state.mode === "train") missing = "Take a step. The picture will show that step, including gradients.";
  if (!ran && state.mode === "generate") missing = "Generate a continuation. Each new token is one pass through the block.";
  if (!ran && state.mode === "flow") missing = "Play the flow. Each step will show the tensors that enter and leave.";
  if (ran && spec.module === "loss") missing = "Loss is computed during training. Take a step in Train.";
  if (ran && spec.module === "sampler") missing = "The sampler runs during generation. Generate a continuation.";
  return { ...spec, tensors: {}, meta: {}, missing };
}

function tokenLabels(event) {
  return event?.meta?.tokens || [];
}

async function api(url, body) {
  const response = await fetch(url, body === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}

function remember(payload) {
  if (payload.loss_history) state.lossHistory = payload.loss_history;
  if (typeof payload.step === "number") state.step = payload.step;
}

function stopPlay() {
  state.playing = false;
  if (state.timer) clearInterval(state.timer);
  state.timer = null;
}

function togglePlay() {
  if (state.playing) {
    stopPlay();
    render();
    return;
  }
  state.mode = "lesson";
  state.playing = true;
  state.timer = setInterval(() => {
    if (state.moduleIndex >= state.catalog.length - 1) {
      stopPlay();
      render();
      return;
    }
    state.moduleIndex += 1;
    state.showMath = "";
    state.mathStep = "";
    render();
  }, 1400);
  render();
}

function shownToken(event) {
  const count = tokenLabels(event).length || 1;
  return Math.max(0, Math.min(state.token, count - 1));
}

function modeUses(module) {
  if (state.mode === "intro" || state.mode === "lesson") return true;
  if (module === "loss") return state.mode === "train";
  if (module === "sampler") return state.mode === "generate" || state.mode === "flow";
  return true;
}

function visibleIndexes() {
  return state.catalog.flatMap((spec, index) => (modeUses(spec.module) ? [index] : []));
}

function ensureVisibleModule() {
  if (state.mode === "intro" || !state.catalog.length) return;
  if (modeUses(state.catalog[state.moduleIndex]?.module)) return;
  const first = visibleIndexes()[0];
  if (first !== undefined) state.moduleIndex = first;
}

function moveModule(delta) {
  const visible = visibleIndexes();
  if (!visible.length) return;
  const at = visible.indexOf(state.moduleIndex);
  const next = visible[Math.max(0, Math.min(visible.length - 1, (at < 0 ? 0 : at) + delta))];
  state.moduleIndex = next;
}

function render() {
  if (state.mode === "flow" && state.flow) syncFlowModule();
  ensureVisibleModule();
  const event = current();
  const labels = tokenLabels(event);
  const token = shownToken(event);
  const heads = window.MiniViz.headCount(event);
  if (heads > 1) state.head = Math.max(0, Math.min(state.head, heads - 1));

  $("params").textContent = String(state.paramCount);
  $("blurb").textContent = BLURB[state.mode];
  $("error").hidden = !state.error;
  $("error").textContent = state.error;

  document.querySelectorAll(".modes button").forEach((button) => {
    button.setAttribute("aria-selected", String(button.dataset.mode === state.mode));
  });
  renderToolbar();
  renderPipeline(event);
  if (state.mode === "intro") {
    $("chips").hidden = true;
    renderIntro();
    renderExplainIntro();
    return;
  }
  if (state.mode === "flow") {
    $("chips").hidden = true;
    renderFlow();
    renderExplain(event);
    return;
  }
  $("chips").hidden = false;
  renderChips(labels, token);
  renderStage(event, heads, token);
  renderExplain(event);
}

function button(label, onClick, opts = {}) {
  const node = document.createElement("button");
  node.type = "button";
  node.textContent = label;
  if (opts.primary) node.className = "primary";
  node.disabled = Boolean(opts.disabled);
  node.addEventListener("click", onClick);
  return node;
}

function renderToolbar() {
  const bar = $("toolbar");
  bar.replaceChildren();
  if (state.mode === "intro") {
    bar.append(button("Start the lesson", () => openLesson("tokenizer"), { primary: true }));
    return;
  }
  if (state.mode === "lesson") {
    bar.append(button(state.playing ? "Pause" : "Play the path", togglePlay, { primary: true }));
    bar.append(button("Restart", () => { stopPlay(); state.moduleIndex = 0; state.token = 2; render(); }));
    return;
  }
  if (state.mode === "train") {
    const note = document.createElement("p");
    note.className = "quiet";
    note.textContent = "Training input is fixed: six rows, aaaaaaa through fffffff. The picture shows the a row.";
    bar.append(note);
    bar.append(button("Step", () => runTrain(1), { primary: true, disabled: state.busy }));
    bar.append(button("Train 25", () => runTrain(25), { disabled: state.busy }));
    bar.append(button("Reset weights", () => resetWeights(), { disabled: state.busy }));
    if (state.lossHistory.length) bar.append(sparkline(state.lossHistory, state.step));
    return;
  }
  const field = document.createElement("label");
  field.className = "field";
  field.append("Text");
  const input = document.createElement("input");
  input.type = "text";
  input.value = state.text;
  input.maxLength = 16;
  input.setAttribute("aria-label", "Symbols");
  input.addEventListener("input", () => {
    state.text = input.value;
    if (state.mode === "flow") resetFlowRun();
  });
  field.append(input);
  bar.append(field);
  const keys = document.createElement("div");
  keys.className = "keys";
  ["a", "b", "c", "d", "e", "f"].forEach((symbol) => {
    keys.append(button(symbol, () => {
      state.text = `${state.text}${symbol}`.slice(0, 16);
      input.value = state.text;
      if (state.mode === "flow") {
        resetFlowRun();
        render();
      }
    }));
  });
  bar.append(keys);
  if (state.mode === "forward") {
    bar.append(button("Run", () => runForward(), { primary: true, disabled: state.busy }));
  }
  if (state.mode === "flow") {
    bar.append(button(state.flowPlaying ? "Pause" : "Play", toggleFlow, { primary: true, disabled: state.busy }));
    bar.append(button("Back", () => stepFlow(-1), { disabled: state.busy || !state.flow }));
    bar.append(button("Next", () => stepFlow(1), { disabled: state.busy || !state.flow }));
  }
  if (state.mode === "generate") {
    const temp = document.createElement("label");
    temp.className = "field";
    temp.append(`Temperature ${state.genTemp.toFixed(2)}`);
    const slider = document.createElement("input");
    slider.type = "range";
    slider.min = "0";
    slider.max = "1.5";
    slider.step = "0.05";
    slider.value = String(state.genTemp);
    slider.setAttribute("aria-label", "Sampling temperature");
    slider.addEventListener("input", () => {
      state.genTemp = Number(slider.value);
      temp.childNodes[0].textContent = `Temperature ${state.genTemp.toFixed(2)}`;
    });
    temp.append(slider);
    bar.append(temp);
    bar.append(button("Generate", () => runGenerate(), { primary: true, disabled: state.busy }));
    const frames = state.generate?.frames || [];
    frames.forEach((frame, index) => {
      const picked = frame.picked ? ` → ${frame.picked.label}` : "";
      const node = button(`${frame.label}${picked}`, () => { state.frame = index; render(); });
      node.classList.add("frame");
      if (index === state.frame) node.classList.add("on");
      bar.append(node);
    });
  }
}

function sparkline(values, step) {
  const wrap = document.createElement("div");
  wrap.className = "spark";
  const w = 120;
  const h = 28;
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const span = hi - lo || 1;
  const d = values.map((value, index) => {
    const x = values.length === 1 ? 0 : (index / (values.length - 1)) * w;
    const y = h - 2 - ((value - lo) / span) * (h - 4);
    return `${index ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("width", String(w));
  svg.setAttribute("height", String(h));
  svg.setAttribute("aria-label", "Loss over training steps");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", d);
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "#e0a15a");
  path.setAttribute("stroke-width", "1.5");
  svg.append(path);
  wrap.append(svg);
  const label = document.createElement("span");
  label.textContent = `step ${step}  loss ${values[values.length - 1].toFixed(3)}`;
  wrap.append(label);
  return wrap;
}

function renderPipeline(active) {
  const nav = $("pipeline");
  nav.replaceChildren();
  state.maxGrad = Math.max(1e-8, ...events().map(gradRms));
  let group = "";
  state.catalog.forEach((spec, index) => {
    if (!modeUses(spec.module)) return;
    if (spec.group !== group) {
      group = spec.group;
      const label = document.createElement("div");
      label.className = "group-label";
      label.textContent = group;
      nav.append(label);
    }
    const ran = events().length > 0;
    const present = !ran || events().some((event) => event.module === spec.module);
    const event = events().find((item) => item.module === spec.module);
    const node = document.createElement("button");
    node.type = "button";
    const selected = state.mode !== "intro" && index === state.moduleIndex;
    node.className = `step${selected ? " on" : ""}${present ? "" : " missing"}`;
    node.addEventListener("click", () => {
      selectModule(spec.module);
    });
    const idx = document.createElement("span");
    idx.className = "idx";
    idx.textContent = String(index + 1).padStart(2, "0");
    const name = document.createElement("span");
    name.textContent = spec.title;
    node.append(iconNode(spec.icon), idx, name);
    const rms = gradRms(event);
    if (rms > 0 && active) {
      const bar = document.createElement("span");
      bar.className = "gbar";
      const fill = document.createElement("span");
      fill.style.width = `${Math.min(100, rms / (state.maxGrad || rms) * 100)}%`;
      bar.append(fill);
      node.append(bar);
    }
    nav.append(node);
  });
  nav.querySelector(".step.on")?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

function gradRms(event) {
  if (!event) return 0;
  let sum = 0;
  let count = 0;
  Object.entries(event.tensors || {}).forEach(([name, tensor]) => {
    if (!name.endsWith("_grad")) return;
    const stack = [tensor.values];
    while (stack.length) {
      const value = stack.pop();
      if (Array.isArray(value)) stack.push(...value);
      else if (typeof value === "number") { sum += value * value; count += 1; }
    }
  });
  return count ? Math.sqrt(sum / count) : 0;
}

function renderChips(labels, token) {
  const row = $("chips");
  row.replaceChildren();
  labels.forEach((label, index) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = `chip${index === token ? " on" : ""}`;
    chip.textContent = label;
    chip.addEventListener("click", () => { state.token = index; render(); });
    row.append(chip);
  });
}

function renderStage(event, heads, token) {
  const stage = $("stage");
  stage.replaceChildren();
  if (!event) {
    stage.append(paragraph("Loading the lesson…"));
    return;
  }
  const head = document.createElement("div");
  head.className = "stage-head";
  const title = document.createElement("h2");
  title.textContent = event.title;
  const titleRow = document.createElement("div");
  titleRow.className = "stage-head-row";
  titleRow.append(iconNode(event.icon || state.catalog[state.moduleIndex]?.icon), title);
  const formula = document.createElement("code");
  formula.textContent = event.formula;
  head.append(titleRow, formula);
  if (heads > 1 && !event.missing) {
    const picker = document.createElement("div");
    picker.className = "heads";
    picker.append("Head");
    for (let index = 0; index < heads; index += 1) {
      const node = button(String(index), () => { state.head = index; render(); });
      node.classList.add("head-btn");
      if (index === state.head) node.classList.add("on");
      picker.append(node);
    }
    head.append(picker);
  }
  stage.append(head);
  if (event.visual === "sample" && !event.missing) {
    const key = `${state.mode}:${state.frame}:${event.order}`;
    if (state.tempKey !== key) {
      state.temperature = Number(event.meta.temperature ?? 1) || 1;
      state.tempKey = key;
    }
  }
  const host = document.createElement("div");
  stage.append(host);
  const neighbor = moduleNeighbors();
  window.MiniViz.render(host, event, {
    token,
    head: state.head,
    unit: state.unit,
    keyIndex: state.keyIndex,
    temperature: state.temperature,
    from: neighbor.from,
    to: neighbor.to,
    mathOpen: (step) => state.mathStep === `${event.module}:${step}`,
  }, {
    token: (index) => { state.token = index; render(); },
    head: (index) => { state.head = index; render(); },
    unit: (index) => { state.unit = index; render(); },
    key: (index) => { state.keyIndex = index; render(); },
    temperature: (value) => { state.temperature = value; },
    mathStep: (step) => {
      const key = `${event.module}:${step}`;
      state.mathStep = state.mathStep === key ? "" : key;
      render();
    },
  });
  if (!event.missing) {
    const showing = state.showMath === event.module;
    const scaleSteps = event.visual === "scale";
    const note = document.createElement("p");
    note.className = "note";
    if (event.meta?.note) note.append(event.meta.note + " ");
    const link = document.createElement("button");
    link.type = "button";
    link.className = "math-link";
    link.textContent = showing
      ? (scaleSteps ? "Hide all the math" : "Hide the math")
      : (scaleSteps ? "Show all the math" : "Show the math");
    link.addEventListener("click", () => {
      state.showMath = showing ? "" : event.module;
      render();
    });
    note.append(link);
    if (event.real_model_href) {
      const ext = document.createElement("a");
      ext.className = "math-link";
      ext.href = event.real_model_href;
      ext.target = "_blank";
      ext.rel = "noopener noreferrer";
      ext.textContent = " In a real model";
      note.append(ext);
    }
    stage.append(note);
    if (showing) stage.append(window.MiniViz.worked(event));
  }
}

const FLOWS = {
  tokenizer: ["", "Embedding"],
  embed: ["Tokenizer", "RMSNorm"],
  "block.0.attn.rmsnorm": ["Embedding", "Query, Key, and Value"],
  "block.0.attn.q": ["RMSNorm", "RoPE"],
  "block.0.attn.k": ["RMSNorm", "RoPE"],
  "block.0.attn.v": ["RMSNorm", "Mix values"],
  "block.0.attn.rope": ["Query and Key", "KV cache"],
  "block.0.attn.cache": ["RoPE", "Repeat keys"],
  "block.0.attn.repeat": ["KV cache", "Scores"],
  "block.0.attn.scores": ["RoPE", "Causal mask"],
  "block.0.attn.mask": ["Scores", "Softmax"],
  "block.0.attn.softmax": ["Causal mask", "Mix values"],
  "block.0.attn.mix": ["Softmax", "Output projection"],
  "block.0.attn.out": ["Mix values", "Residual add"],
  "block.0.attn.residual": ["Embedding", "the feed-forward"],
  "block.0.mlp.rmsnorm": ["the attention residual", "Gate and Up"],
  "block.0.mlp.gate": ["RMSNorm", "SiLU"],
  "block.0.mlp.up": ["RMSNorm", "Gate multiply"],
  "block.0.mlp.silu": ["Gate projection", "Gate multiply"],
  "block.0.mlp.mul": ["SiLU and Up", "Down projection"],
  "block.0.mlp.down": ["Gate multiply", "Residual add"],
  "block.0.mlp.residual": ["the attention residual", "Final RMSNorm"],
  "final.rmsnorm": ["the feed-forward residual", "LM head"],
  lm_head: ["Final RMSNorm", "Loss"],
  loss: ["LM head", ""],
  sampler: ["LM head", ""],
};

function moduleNeighbors() {
  const spec = state.catalog[state.moduleIndex];
  const flow = FLOWS[spec?.module];
  if (!flow) return { from: "", to: "" };
  return { from: flow[0], to: flow[1] };
}

function renderExplain(event) {
  const aside = $("explain");
  aside.replaceChildren();
  if (!event) return;
  const title = document.createElement("h2");
  title.textContent = event.title;
  const formula = document.createElement("p");
  const code = document.createElement("code");
  code.textContent = event.formula;
  formula.append(code);
  const role = document.createElement("p");
  role.className = "role";
  role.textContent = event.role;
  aside.append(title, formula, role);
  if (event.why) {
    const why = document.createElement("p");
    why.className = "why";
    const label = document.createElement("strong");
    label.textContent = "Why this step. ";
    why.append(label, event.why);
    aside.append(why);
  }
  if (event.points?.length) {
    const list = document.createElement("ul");
    list.className = "points";
    event.points.forEach((text) => {
      const item = document.createElement("li");
      item.textContent = text;
      list.append(item);
    });
    aside.append(list);
  }
  if (event.real_model || event.real_model_href) {
    const block = document.createElement("p");
    block.className = "real-model";
    const label = document.createElement("strong");
    label.textContent = "In a real model. ";
    block.append(label);
    if (event.real_model) block.append(event.real_model);
    if (event.real_model_href) {
      if (event.real_model) block.append(" ");
      const link = document.createElement("a");
      link.className = "math-link";
      link.href = event.real_model_href;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = "Read the paper";
      block.append(link);
    }
    aside.append(block);
  }
  if (event.missing) {
    aside.append(paragraph(event.missing));
    return;
  }
  const names = Object.keys(event.tensors || {});
  if (!names.length) return;
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  summary.textContent = "Tensors";
  details.append(summary);
  const list = document.createElement("dl");
  list.className = "shapes";
  names.forEach((name) => {
    const tensor = event.tensors[name];
    const dt = document.createElement("dt");
    dt.textContent = name;
    const dd = document.createElement("dd");
    dd.textContent = `${tensor.shape.join(" × ")}  ${tensor.kind}`;
    list.append(dt, dd);
  });
  details.append(list);
  aside.append(details);
}

function selectModule(moduleId) {
  stopPlay();
  stopFlow();
  if (state.mode === "flow" && state.flow) {
    const at = flowEvents().findIndex((event) => event.module === moduleId);
    if (at >= 0) {
      state.flowStep = at;
      state.flowPhase = 1;
    }
  }
  const index = state.catalog.findIndex((spec) => spec.module === moduleId);
  state.moduleIndex = index >= 0 ? index : 0;
  state.showMath = "";
  state.mathStep = "";
  state.error = "";
  if (state.mode === "intro") state.mode = "lesson";
  render();
}

function openLesson(moduleId) {
  stopPlay();
  const index = state.catalog.findIndex((spec) => spec.module === moduleId);
  state.moduleIndex = index >= 0 ? index : 0;
  state.mode = "lesson";
  state.error = "";
  state.showMath = "";
  state.mathStep = "";
  render();
}

function renderIntro() {
  const stage = $("stage");
  stage.replaceChildren();
  if (!state.catalog.length) {
    stage.append(paragraph(state.error || "Loading the model…"));
    return;
  }
  const root = document.createElement("div");
  root.className = "intro";
  const lead = document.createElement("p");
  lead.className = "lead";
  lead.textContent = "This is a decoder-only transformer small enough to read by hand. One block, a vocabulary of eight tokens, and 116 learned numbers. The same path runs in the lesson and in a real forward pass.";
  root.append(lead);

  root.append(sectionTitle("The path"));
  const flow = document.createElement("div");
  flow.className = "flow";
  [
    ["01", "Tokenizer", "tokenizer", "abb becomes the ids 0, 2, 3, 3. BOS is id 0. The lesson stays on these four positions."],
    ["02", "Embedding", "embed", "Each id copies one row of 4 learned numbers. That row is the token's vector."],
    ["03", "Attention", "block.0.attn.rmsnorm", "Each position scores the earlier positions and mixes their values into an update."],
    ["04", "Feed-forward", "block.0.mlp.rmsnorm", "The same position is stretched, gated, and written back. It does not read its neighbors."],
    ["05", "LM head", "lm_head", "The vector is dotted with every vocabulary row. Each dot is a score for that token."],
    ["06", "Loss and sampler", "loss", "Training scores the true next token. Generation turns the scores into one drawn token."],
  ].forEach(([num, title, moduleId, detail]) => {
    const node = document.createElement("button");
    node.type = "button";
    const n = document.createElement("span");
    n.className = "n";
    n.textContent = num;
    const name = document.createElement("strong");
    name.textContent = title;
    const body = document.createElement("span");
    body.className = "detail";
    body.textContent = detail;
    const go = document.createElement("span");
    go.className = "go";
    go.textContent = "Open";
    node.append(n, name, go, body);
    node.addEventListener("click", () => openLesson(moduleId));
    flow.append(node);
  });
  root.append(flow);

  root.append(sectionTitle("Words on the pictures"));
  const concepts = document.createElement("div");
  concepts.className = "concepts";
  [
    ["Tensor", "A tensor is a block of numbers with a shape: the size of each axis. One number is a scalar. A vector has one axis, so the embedding of a token here is shape [4], four numbers. A matrix has two axes: the embedding table is shape [8, 4], eight vocabulary rows by four numbers. A forward pass adds a batch axis, so four tokens are shape [1, 4, 4]: one example, four positions, four numbers at each position. Every picture after the tokenizer is one of these blocks."],
    ["Shape", "Shape is that list of axis sizes, written in brackets. [8, 4] means 8 rows and 4 columns. The order is the order of the axes, so [1, 4, 4] is batch, then position, then the model width."],
    ["Token and vocabulary", "A token is one item from a fixed vocabulary. This vocabulary is BOS, EOS, and the letters a through f. The id is the token's index: BOS is 0, EOS is 1, and a is 2. The tokenizer's only job is to turn characters into those ids."],
    ["Parameter", "A parameter is one learned number stored in a weight tensor. This model has 116. The count at the top left opens the list. The embedding table is tied to the LM head, so those 32 numbers are stored once and used for both the lookup and the final scores."],
    ["Embedding", "An embedding is the vector a token carries into the block. The table has a row for each vocabulary id. Looking up id 2 copies the row for a. That step is a copy, and the later layers are where the multiplies happen."],
    ["Residual stream", "The residual stream is the vector that walks from the embedding to the LM head. Attention computes an update and adds it on. The feed-forward does the same. The sum keeps what earlier steps already wrote."],
    ["Attention", "Attention lets one position read earlier positions. It builds a query (what this position wants), a key (what each position offers), and a value (the content to pass on). The query is dotted with each key, the future is blocked, and the values are mixed by the resulting weights."],
    ["Head", "A head is one slice of attention. There are 2 query heads of width 2, and 2 × 2 equals the model width of 4. There is 1 key/value head, copied so both query heads can read it. That sharing is grouped-query attention."],
  ].forEach(([title, body]) => {
    const card = document.createElement("article");
    card.className = "concept";
    const heading = document.createElement("h3");
    heading.textContent = title;
    const copy = document.createElement("p");
    copy.textContent = body;
    card.append(heading, copy);
    concepts.append(card);
  });
  root.append(concepts);

  root.append(sectionTitle("This model's sizes"));
  const cfg = state.config || {};
  const facts = document.createElement("dl");
  facts.className = "facts";
  [
    ["parameters", String(state.paramCount), "learned numbers"],
    ["vocabulary", String(cfg.vocab_size ?? state.vocab.length), "tokens"],
    ["d_model", String(cfg.d_model ?? ""), "width of the residual stream"],
    ["layers", String(cfg.n_layers ?? ""), "decoder block"],
    ["query heads", String(cfg.n_heads ?? ""), "slices of attention"],
    ["key/value heads", String(cfg.n_kv_heads ?? ""), "shared across the query heads"],
    ["head width", String(cfg.head_dim ?? ""), "numbers inside one head"],
    ["feed-forward width", String(cfg.d_ff ?? ""), "width inside the gate"],
    ["max sequence", String(cfg.max_seq ?? ""), "longest row of tokens"],
    ["learning rate", String(cfg.lr ?? ""), "AdamW step size"],
  ].forEach(([name, value, gloss]) => {
    const dt = document.createElement("dt");
    dt.textContent = name;
    const dd = document.createElement("dd");
    dd.textContent = `${value}  ${gloss}`;
    facts.append(dt, dd);
  });
  root.append(facts);
  const vocab = document.createElement("div");
  vocab.className = "vocab-row";
  vocab.setAttribute("aria-label", "Vocabulary");
  state.vocab.forEach((label, index) => {
    const chip = document.createElement("span");
    chip.textContent = `${index} ${label}`;
    vocab.append(chip);
  });
  root.append(vocab);
  stage.append(root);
}

function sectionTitle(text) {
  const node = document.createElement("h2");
  node.textContent = text;
  return node;
}

function renderExplainIntro() {
  const aside = $("explain");
  aside.replaceChildren();
  const title = document.createElement("h2");
  title.textContent = "How to read this";
  const role = document.createElement("p");
  role.className = "role";
  role.textContent = "The center is the map. Open any step, or use the list on the left, and the lesson shows that operation with numbers. Forward, Train, Generate, and Flow run the 116 learned weights.";
  aside.append(title, role);
}

function paragraph(text) {
  const node = document.createElement("p");
  node.className = "empty";
  node.textContent = text;
  return node;
}

const ICON_PATHS = {
  letters: "M4 5h5v4H4zM11 5h5v4h-5zM4 11h12v4H4z",
  table: "M3.5 4.5h13v11h-13zM3.5 8h13M3.5 11.5h13M8 4.5v11",
  scale: "M4 15V8M10 15V4M16 15v-5M3 15h14",
  query: "M8.2 8.2a2.6 2.6 0 1 1 2.8 2.6V13M11 16h.01",
  key: "M7.5 12a3.2 3.2 0 1 0 0-6.4 3.2 3.2 0 0 0 0 6.4zm3.1.2 5.4 5.4M14.2 14.4l1.8-1.8",
  value: "M4 6.5h12v7H4zM7 10h6",
  turn: "M15 7a6 6 0 1 0 .4 6.2M15 7V3.8M15 7h3.2",
  save: "M5 3.5h7.2L16 7.2V16.5H5zM8 3.5v4.2h5.2",
  copy: "M7.5 7.5h8v8h-8zM4.5 4.5h8v3",
  grid: "M3.5 3.5h5.5v5.5H3.5zM11 3.5h5.5v5.5H11zM3.5 11h5.5v5.5H3.5zM11 11h5.5v5.5H11z",
  block: "M4 10h12M10 4v12",
  bars: "M4.5 15V10M10 15V5M15.5 15v-7",
  blend: "M3.5 10c2.4-4.4 10.6-4.4 13 0-2.4 4.4-10.6 4.4-13 0zM10 8.2a1.8 1.8 0 1 0 0 3.6 1.8 1.8 0 0 0 0-3.6z",
  join: "M3.5 5.5h5v9h-5zM11.5 5.5h5v9h-5zM8.5 10h3",
  plus: "M10 3.5v13M3.5 10h13",
  switch: "M3.5 10h5.2l2.2-4.2H16.5M10.8 10l2.2 4.2H16.5",
  widen: "M3.5 10h13M12.2 5.8 16.5 10l-4.3 4.2",
  curve: "M3.5 14.5c2.6 0 2.6-9 6.5-9s3.9 9 6.5 9",
  times: "M5.5 5.5 14.5 14.5M14.5 5.5 5.5 14.5",
  shrink: "M16.5 10h-13M8.2 5.8 3.5 10l4.7 4.2",
  scores: "M4 15.5h3.2V9H4zM8.4 15.5h3.2V4.5H8.4zM12.8 15.5H16v-5h-3.2z",
  target: "M10 3.5a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zm0 3.2a3.3 3.3 0 1 0 0 6.6 3.3 3.3 0 0 0 0-6.6z",
  pick: "M4 10h8.5M10.2 6.8 13.8 10l-3.6 3.2",
  dot: "M10 8a2 2 0 1 0 0 4 2 2 0 0 0 0-4z",
};

function iconNode(name) {
  const badge = document.createElement("span");
  badge.className = "icon-badge";
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "step-icon");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", ICON_PATHS[name] || ICON_PATHS.dot);
  path.setAttribute("fill", "none");
  path.setAttribute("stroke", "currentColor");
  path.setAttribute("stroke-width", "1.7");
  path.setAttribute("stroke-linecap", "round");
  path.setAttribute("stroke-linejoin", "round");
  svg.append(path);
  badge.append(svg);
  return badge;
}

const FLOW_IO = {
  tokenizer: { inn: [], out: ["ids"], text: true },
  embed: { inn: ["ids"], use: ["table"], out: ["out"] },
  "block.0.attn.rmsnorm": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.attn.q": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.attn.k": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.attn.v": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.attn.rope": { inn: ["q_in", "k_in"], out: ["q_out", "k_out"] },
  "block.0.attn.cache": { inn: ["k", "v"], out: ["k", "v"] },
  "block.0.attn.repeat": { inn: ["k_in", "v_in"], out: ["k_out", "v_out"] },
  "block.0.attn.scores": { inn: ["q", "k"], out: ["scores"] },
  "block.0.attn.mask": { inn: ["inp"], out: ["out"] },
  "block.0.attn.softmax": { inn: ["inp"], out: ["out"] },
  "block.0.attn.mix": { inn: ["weights", "v"], out: ["out"] },
  "block.0.attn.out": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.attn.residual": { inn: ["stream", "delta"], out: ["out"] },
  "block.0.mlp.rmsnorm": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.mlp.gate": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.mlp.up": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.mlp.silu": { inn: ["inp"], out: ["out"] },
  "block.0.mlp.mul": { inn: ["gate", "up"], out: ["out"] },
  "block.0.mlp.down": { inn: ["inp"], use: ["weight"], out: ["out"] },
  "block.0.mlp.residual": { inn: ["stream", "delta"], out: ["out"] },
  "final.rmsnorm": { inn: ["inp"], use: ["weight"], out: ["out"] },
  lm_head: { inn: ["hidden"], use: ["table"], out: ["logits"] },
  sampler: { inn: ["logits"], out: ["probs"] },
};

function stopFlow() {
  state.flowPlaying = false;
  if (state.flowTimer) window.clearTimeout(state.flowTimer);
  state.flowTimer = 0;
}

function resetFlowRun() {
  stopFlow();
  state.flow = null;
  state.flowText = "";
  state.flowFrame = 0;
  state.flowStep = 0;
  state.flowPhase = 0;
}

function flowFinished() {
  const frames = state.flow?.frames || [];
  if (!frames.length) return false;
  const events = frames[frames.length - 1]?.events || [];
  return state.flowFrame === frames.length - 1
    && state.flowStep === events.length - 1
    && state.flowPhase === 1;
}

function flowPassNote(frames) {
  const pass = state.flowFrame + 1;
  const total = frames.length;
  const picked = frames[state.flowFrame]?.picked?.label;
  if (state.flowFrame === 0) {
    return `Pass ${pass} of ${total} reads the whole input, including the start mark BOS, and picks the first new token. The model writes one token per pass. Flow asks for up to 4 new tokens, so there can be 4 passes. A pass is one full trip through the model.`;
  }
  const samplerDone = state.flowPhase === 1 && flowEvents()[state.flowStep]?.module === "sampler";
  const written = samplerDone && picked ? ` This pass picked ${picked}.` : "";
  return `Pass ${pass} of ${total} reads only the token written on the previous pass. The keys and values from earlier tokens stay saved, so the model does not reread the whole line. Then it picks the next new token.${written}`;
}

function flowWritten() {
  if (!state.flow) return [...String(state.text || "a")];
  const frames = state.flow.frames || [];
  const labels = [...(frames[0]?.events?.[0]?.meta?.tokens || [])];
  const samplerDone = state.flowPhase === 1 && flowEvents()[state.flowStep]?.module === "sampler";
  const last = samplerDone ? state.flowFrame : state.flowFrame - 1;
  for (let index = 0; index <= last; index += 1) {
    const picked = frames[index]?.picked?.label;
    if (picked) labels.push(picked);
  }
  return labels;
}

function flowEvents() {
  return state.flow?.frames?.[state.flowFrame]?.events || [];
}

function syncFlowModule() {
  const event = flowEvents()[state.flowStep];
  if (!event) return;
  const index = state.catalog.findIndex((spec) => spec.module === event.module);
  if (index >= 0) state.moduleIndex = index;
}

async function toggleFlow() {
  if (state.flowPlaying) {
    stopFlow();
    render();
    return;
  }
  if (!state.flow || state.flowText !== state.text || flowFinished()) {
    await guard(async () => {
      state.flow = await api("/api/generate", { text: state.text, max_new: 4, temperature: state.genTemp });
      state.flowText = state.text;
      state.flowFrame = 0;
      state.flowStep = 0;
      state.flowPhase = 0;
    });
    if (!state.flow) return;
  }
  state.flowPlaying = true;
  render();
  scheduleFlow();
}

function scheduleFlow() {
  if (!state.flowPlaying) return;
  state.flowTimer = window.setTimeout(() => {
    if (!state.flowPlaying) return;
    if (!advanceFlow()) {
      stopFlow();
      render();
      return;
    }
    render();
    scheduleFlow();
  }, 900);
}

function advanceFlow() {
  const frames = state.flow?.frames || [];
  const events = flowEvents();
  if (!events.length) return false;
  if (state.flowPhase === 0) {
    state.flowPhase = 1;
    return true;
  }
  if (state.flowStep < events.length - 1) {
    state.flowStep += 1;
    state.flowPhase = 0;
    syncFlowModule();
    return true;
  }
  if (state.flowFrame < frames.length - 1) {
    state.flowFrame += 1;
    state.flowStep = 0;
    state.flowPhase = 0;
    syncFlowModule();
    return true;
  }
  return false;
}

function stepFlow(delta) {
  stopFlow();
  if (!state.flow) return;
  if (delta > 0) advanceFlow();
  else if (state.flowPhase === 1) state.flowPhase = 0;
  else if (state.flowStep > 0) {
    state.flowStep -= 1;
    state.flowPhase = 1;
  } else if (state.flowFrame > 0) {
    state.flowFrame -= 1;
    state.flowStep = Math.max(0, flowEvents().length - 1);
    state.flowPhase = 1;
  }
  syncFlowModule();
  render();
}

function tensorRows(tensor) {
  if (!tensor) return [];
  const values = tensor.values;
  if (!Array.isArray(values)) return [[values]];
  if (!Array.isArray(values[0])) return [values];
  if (!Array.isArray(values[0][0])) return values[0] ? values : [];
  if (!Array.isArray(values[0][0][0])) return values[0];
  return values[0][0];
}

function flowRole(name, tensor, side) {
  if (tensor?.kind === "weight" || name === "weight" || name === "table") return "configured";
  if (side === "out" && name !== "ids") return "calculated";
  return "input";
}

function flowRoleLabel(role) {
  if (role === "configured") return "Configured";
  if (role === "calculated") return "Calculated";
  return "Input";
}

function flowCard(name, tensor, kind, tokens) {
  const role = flowRole(name, tensor, kind);
  const card = document.createElement("div");
  card.className = `flow-card ${role}${kind === "out" ? " out" : ""}`;
  const title = document.createElement("b");
  title.textContent = name;
  const tag = document.createElement("em");
  tag.textContent = flowRoleLabel(role);
  const shape = document.createElement("small");
  shape.textContent = tensor ? `[${tensor.shape.join(", ")}]` : "";
  card.append(title, tag, shape);
  if (name === "ids" && tokens?.length) {
    const labels = document.createElement("small");
    labels.textContent = tokens.join(" ");
    card.append(labels);
  }
  const grid = document.createElement("div");
  grid.className = "flow-grid";
  tensorRows(tensor).slice(0, 6).forEach((row) => {
    const line = document.createElement("div");
    const cells = Array.isArray(row) ? row : [row];
    cells.slice(0, 8).forEach((value) => {
      const cell = document.createElement("i");
      cell.textContent = value === null || value === undefined
        ? "·"
        : (typeof value === "number" ? (Number.isInteger(value) ? String(value) : value.toFixed(2)) : String(value));
      line.append(cell);
    });
    grid.append(line);
  });
  card.append(grid);
  return card;
}

function renderFlow() {
  const stage = $("stage");
  stage.replaceChildren();
  const root = document.createElement("div");
  root.className = "run-flow";
  const frames = state.flow?.frames || [];
  const written = document.createElement("div");
  written.className = "flow-out";
  const lead = document.createElement("b");
  lead.textContent = state.flow ? "Written" : "Input";
  written.append(lead);
  const shown = flowWritten();
  shown.forEach((label, index) => {
    const chip = document.createElement("span");
    chip.textContent = label;
    const promptCount = state.flow ? (state.flow.frames?.[0]?.events?.[0]?.meta?.tokens?.length || 0) : shown.length;
    chip.className = index < promptCount ? "input" : "fresh";
    if (state.flow && index === shown.length - 1 && state.flowPhase === 1 && flowEvents()[state.flowStep]?.module === "sampler") {
      chip.classList.add("new");
    }
    written.append(chip);
  });
  root.append(written);
  const legend = document.createElement("div");
  legend.className = "flow-legend";
  [
    ["input", "Input"],
    ["calculated", "Calculated"],
    ["configured", "Configured"],
  ].forEach(([role, label]) => {
    const item = document.createElement("span");
    item.className = role;
    item.textContent = label;
    legend.append(item);
  });
  root.append(legend);
  if (!state.flow) {
    root.append(paragraph("Press Play. The model writes one new token per pass, up to 4. Each pass walks every step and shows the tensors that go in and the tensors that come out."));
    stage.append(root);
    return;
  }
  const event = flowEvents()[state.flowStep];
  if (!event) {
    stage.append(root);
    return;
  }
  syncFlowModule();
  const now = document.createElement("div");
  now.className = "flow-now";
  const icon = iconNode(event.icon);
  icon.classList.add("flow-icon");
  const heading = document.createElement("h2");
  heading.textContent = `${event.title} · writing token ${state.flowFrame + 1} of ${frames.length}`;
  now.append(icon, heading);
  root.append(now);
  const passNote = document.createElement("p");
  passNote.className = "flow-pass";
  passNote.textContent = flowPassNote(frames);
  root.append(passNote);
  const phase = document.createElement("p");
  phase.className = "quiet";
  phase.textContent = state.flowPhase === 0
    ? "These tensors go in. The next beat shows what comes out."
    : "These tensors came out. The next beat sends them into the following step.";
  root.append(phase);
  const io = FLOW_IO[event.module] || { inn: [], out: Object.keys(event.tensors || {}) };
  const cols = document.createElement("div");
  cols.className = "flow-cols";
  const inn = document.createElement("div");
  inn.className = "flow-col";
  const inTitle = document.createElement("h3");
  inTitle.textContent = "Goes in";
  inn.append(inTitle);
  if (io.text) {
    const card = document.createElement("div");
    card.className = "flow-card input";
    const title = document.createElement("b");
    title.textContent = "text";
    const tag = document.createElement("em");
    tag.textContent = "Input";
    const body = document.createElement("small");
    body.textContent = event.meta?.text || state.text;
    card.append(title, tag, body);
    inn.append(card);
  }
  (io.inn || []).forEach((name) => inn.append(flowCard(name, event.tensors[name], "in", event.meta?.tokens)));
  (io.use || []).forEach((name) => inn.append(flowCard(name, event.tensors[name], "in", event.meta?.tokens)));
  const out = document.createElement("div");
  out.className = "flow-col";
  const outTitle = document.createElement("h3");
  outTitle.textContent = "Comes out";
  out.append(outTitle);
  if (state.flowPhase === 0) {
    out.append(paragraph("Waiting for this step to finish."));
  } else {
    (io.out || []).forEach((name) => out.append(flowCard(name, event.tensors[name], "out", event.meta?.tokens)));
    if (event.module === "sampler" && event.meta?.chosen_label) {
      const picked = document.createElement("p");
      picked.className = "note";
      picked.textContent = `Picked ${event.meta.chosen_label}.`;
      out.append(picked);
    }
  }
  cols.append(inn, out);
  root.append(cols);
  stage.append(root);
}

async function runForward() {
  await guard(async () => {
    state.forward = await api("/api/forward", { text: state.text });
    remember(state.forward);
    state.token = Math.min(2, (state.forward.events[0]?.meta?.tokens?.length || 1) - 1);
  });
}

async function runTrain(steps) {
  await guard(async () => {
    state.train = await api("/api/train", { steps });
    remember(state.train);
  });
}

async function runGenerate() {
  await guard(async () => {
    state.generate = await api("/api/generate", {
      text: state.text,
      max_new: 6,
      temperature: state.genTemp,
    });
    remember(state.generate);
    state.frame = 0;
  });
}

async function resetWeights() {
  await guard(async () => {
    await api("/api/reset", {});
    state.train = null;
    state.forward = null;
    state.generate = null;
    state.lossHistory = [];
    state.step = 0;
  });
}

async function guard(work) {
  state.busy = true;
  state.error = "";
  render();
  try {
    await work();
  } catch (error) {
    state.error = error.message || String(error);
  } finally {
    state.busy = false;
    render();
  }
}

function openWeights() {
  const rows = $("weight-rows");
  rows.replaceChildren();
  let total = 0;
  state.weights.forEach((row) => {
    total += row.params;
    const line = document.createElement("div");
    line.className = "weight-row";
    const name = document.createElement("span");
    name.textContent = row.tied ? `${row.name} · tied` : row.name;
    const shape = document.createElement("span");
    shape.textContent = row.shape.join("×");
    const count = document.createElement("b");
    count.textContent = row.tied ? "0 new" : String(row.params);
    line.append(name, shape, count);
    rows.append(line);
  });
  $("weight-total").textContent = `${total} learned weights. The LM head reuses the embedding table.`;
  $("weights").showModal();
}

document.querySelectorAll(".modes button").forEach((button) => {
  button.addEventListener("click", () => {
    stopPlay();
    state.mode = button.dataset.mode;
    state.error = "";
    stopFlow();
    if (state.mode === "flow") {
      const index = state.catalog.findIndex((spec) => spec.module === "tokenizer");
      if (index >= 0) state.moduleIndex = index;
    }
    render();
  });
});

$("params").addEventListener("click", openWeights);

document.addEventListener("keydown", (event) => {
  const tag = document.activeElement?.tagName;
  if (tag === "INPUT" || tag === "TEXTAREA") return;
  if (state.mode === "intro" && ["ArrowRight", "ArrowLeft", "ArrowDown", "ArrowUp"].includes(event.key)) return;
  if (event.key === "ArrowRight") {
    stopPlay();
    moveModule(1);
    render();
  } else if (event.key === "ArrowLeft") {
    stopPlay();
    moveModule(-1);
    render();
  } else if (event.key === "ArrowDown") {
    state.token += 1;
    render();
  } else if (event.key === "ArrowUp") {
    state.token = Math.max(0, state.token - 1);
    render();
  } else if (event.key === " " && state.mode === "lesson") {
    event.preventDefault();
    togglePlay();
  }
});

api("/api/architecture").then((arch) => {
  state.catalog = arch.pipeline;
  state.weights = arch.weights;
  state.paramCount = arch.param_count;
  state.config = arch.config;
  state.vocab = arch.vocab;
  return api("/api/lesson");
}).then((lesson) => {
  state.lesson = lesson;
  render();
}).catch((error) => {
  state.error = error.message || String(error);
  render();
});
