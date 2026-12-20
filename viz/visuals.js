/* global window */
(function () {
  const POS = "#e0a15a";
  const NEG = "#8eadd8";
  const ACCENT = "#8ad7c2";
  const MUTED = "#93a0b0";
  const INK = "#e8eef6";
  const PANEL = "#1c2430";

  function el(tag, attrs, ...kids) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, value]) => {
      if (value === null || value === undefined || value === false) return;
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else if (key.startsWith("on") && typeof value === "function") node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value);
    });
    kids.flat().forEach((kid) => {
      if (kid === null || kid === undefined || kid === false) return;
      node.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
    });
    return node;
  }

  function fmt(value) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "·";
    const abs = Math.abs(value);
    if (abs !== 0 && abs < 0.01) return value.toExponential(1);
    if (abs >= 100) return value.toFixed(0);
    return value.toFixed(2);
  }

  function clamp(value, lo, hi) {
    return Math.max(lo, Math.min(hi, value));
  }

  function vectorAt(tensor, token) {
    const seq = tensor.values[0];
    const row = seq[clamp(token, 0, seq.length - 1)];
    return Array.isArray(row) ? row : [row];
  }

  function scalarAt(tensor, token) {
    if (tensor.shape.length === 1) return tensor.values[clamp(token, 0, tensor.values.length - 1)];
    if (tensor.shape.length === 2) return tensor.values[0][clamp(token, 0, tensor.values[0].length - 1)];
    return vectorAt(tensor, token)[0];
  }

  function idList(tensor) {
    return tensor.shape.length === 1 ? tensor.values : tensor.values[0];
  }

  function atHead(tensor, head, token) {
    const heads = tensor.values[0];
    const chosen = heads[clamp(head, 0, heads.length - 1)];
    return chosen[clamp(token, 0, chosen.length - 1)];
  }

  function matrixAt(tensor, head) {
    if (tensor.shape.length === 2) return tensor.values;
    const heads = tensor.values[0];
    return heads[clamp(head, 0, heads.length - 1)];
  }

  function extent(values) {
    const nums = values.filter((value) => typeof value === "number" && Number.isFinite(value));
    if (!nums.length) return { lo: 0, hi: 1 };
    return { lo: Math.min(0, ...nums), hi: Math.max(0, ...nums) };
  }

  function heat(value, bound) {
    if (typeof value !== "number" || !Number.isFinite(value)) return "#10151c";
    const t = clamp(value / (bound || 1), -1, 1);
    const target = t >= 0 ? [224, 161, 90] : [142, 173, 216];
    const amount = Math.abs(t);
    const rgb = target.map((channel) => Math.round(28 + (channel - 28) * amount));
    return `rgb(${rgb[0]}, ${rgb[1]}, ${rgb[2]})`;
  }

  function ink(value, bound) {
    if (typeof value !== "number") return MUTED;
    return Math.abs(value) / (bound || 1) > 0.72 ? "#14120c" : INK;
  }

  function signedBar(value, max) {
    const width = `${(Math.abs(value) / (max || 1)) * 50}%`;
    const style = value >= 0 ? `left:50%;width:${width}` : `right:50%;width:${width}`;
    return el("span", { class: `vfill ${value < 0 ? "neg" : "pos"}`, style });
  }

  function columns(title, values, labels) {
    const nums = values.filter((value) => typeof value === "number");
    const max = Math.max(1e-6, ...nums.map((value) => Math.abs(value)), 0);
    const col = el("div", { class: "vcol" }, el("div", { class: "vcol-title", text: title }));
    values.forEach((value, index) => {
      col.append(el("div", { class: "vrow" },
        el("span", { class: "vlab", text: labels ? labels[index] : String(index) }),
        el("span", { class: "vtrack" }, signedBar(Number(value) || 0, max)),
        el("span", { class: "vnum", text: fmt(value) })));
    });
    return col;
  }

  function horizontalBars(items, onPick) {
    const max = Math.max(1e-6, ...items.map((item) => Math.abs(item.value) || 0));
    const wrap = el("div", { class: "picture" });
    items.forEach((item) => {
      const width = `${(Math.abs(item.value) / max) * 100}%`;
      const klass = `hbar${item.marked ? " marked" : ""}${item.chosen ? " chosen" : ""}`;
      wrap.append(el("button", {
        class: klass,
        type: "button",
        title: item.title || "",
        onclick: () => onPick && onPick(item.index),
      },
      el("span", { class: "vlab", text: item.label }),
      el("span", { class: "hbar-track" }, el("span", {
        class: `hbar-fill ${item.value < 0 ? "neg" : "pos"}`,
        style: `width:${width}`,
      })),
      el("span", { class: "vnum", text: item.blocked ? "blocked" : fmt(item.value) })));
    });
    return wrap;
  }

  function heatmap(matrix, rowLabels, colLabels, selectedRow, selectedCol, onCell) {
    const flat = matrix.flat().filter((value) => typeof value === "number" && Number.isFinite(value));
    const bound = Math.max(1e-6, ...flat.map((value) => Math.abs(value)), 0);
    const table = el("table", { class: "heat" });
    const head = el("tr", {}, el("th"));
    colLabels.forEach((label) => head.append(el("th", { text: label })));
    table.append(head);
    matrix.forEach((row, r) => {
      const tr = el("tr", {}, el("th", { text: rowLabels[r] || String(r) }));
      row.forEach((value, c) => {
        const blocked = value === null || value === undefined || (typeof value === "number" && !Number.isFinite(value));
        const selected = r === selectedRow && c === selectedCol;
        tr.append(el("td", {}, el("button", {
          class: `heat-cell${blocked ? " blocked" : ""}${selected ? " selected" : ""}`,
          style: blocked ? null : `background:${heat(value, bound)};color:${ink(value, bound)}`,
          title: blocked ? "blocked" : String(value),
          type: "button",
          onclick: () => onCell(r, c),
          text: blocked ? "×" : fmt(value),
        })));
      });
      table.append(tr);
    });
    return el("div", { class: "heat-wrap" }, table);
  }

  function legend() {
    return el("div", { class: "legend" },
      el("span", {}, el("i", { style: `background:${NEG}` }), "negative"),
      el("span", {}, el("i", { style: "background:#1c2430" }), "zero"),
      el("span", {}, el("i", { style: `background:${POS}` }), "positive"),
      el("span", {}, el("i", { style: "background:#10151c" }), "blocked"));
  }

  function planeSvg(width, height, draw) {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "plane");
    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(height));
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("role", "img");
    draw(svg, width, height);
    return svg;
  }

  function svgEl(name, attrs) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", name);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
    return node;
  }

  function arrow(svg, x1, y1, x2, y2, color, width) {
    const group = svgEl("g", {});
    group.append(svgEl("line", { x1, y1, x2, y2, stroke: color, "stroke-width": width, "stroke-linecap": "round" }));
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const head = 8;
    const a = angle + Math.PI * 0.82;
    const b = angle - Math.PI * 0.82;
    group.append(svgEl("polyline", {
      points: `${x2 + Math.cos(a) * head},${y2 + Math.sin(a) * head} ${x2},${y2} ${x2 + Math.cos(b) * head},${y2 + Math.sin(b) * head}`,
      fill: "none",
      stroke: color,
      "stroke-width": width,
      "stroke-linejoin": "round",
    }));
    svg.append(group);
  }

  function axes(svg, cx, cy, radius) {
    svg.append(svgEl("line", { x1: cx - radius, y1: cy, x2: cx + radius, y2: cy, stroke: "#2c3848", "stroke-width": 1 }));
    svg.append(svgEl("line", { x1: cx, y1: cy - radius, x2: cx, y2: cy + radius, stroke: "#2c3848", "stroke-width": 1 }));
  }

  function project(x, y, cx, cy, radius, scale) {
    return [cx + x * scale * radius, cy - y * scale * radius];
  }

  function tokensOf(event) {
    return event.meta.tokens || event.meta.query_tokens || [];
  }

  function pictureTokens(event, ui, emit) {
    const pieces = event.meta.pieces || [];
    const flow = el("div", { class: "token-flow" });
    pieces.forEach((piece, index) => {
      if (index) flow.append(el("span", { class: "flow-arrow", text: "→" }));
      flow.append(el("button", {
        class: `piece${index === ui.token ? " on" : ""}`,
        type: "button",
        onclick: () => emit.token(index),
      }, el("b", { text: piece.label }), el("span", { text: `id ${piece.id}` })));
    });
    const vocab = event.meta.vocab || [];
    const used = new Set(pieces.map((piece) => piece.id));
    const strip = el("div", { class: "vocab" });
    vocab.forEach((label, id) => {
      strip.append(el("span", { class: used.has(id) ? "on" : "" }, label, el("small", { text: String(id) })));
    });
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "Each piece is replaced by its id. The row below is the whole vocabulary, with the id under each token." }),
      flow,
      el("div", { class: "quiet", text: "Vocabulary" }),
      strip);
  }

  function pictureLookup(event, ui, emit) {
    const table = event.tensors.table.values;
    const labels = event.meta.vocab || table.map((_, index) => String(index));
    const ids = idList(event.tensors.ids).map(Number);
    const tokens = event.meta.tokens || ids.map((id) => labels[id] || String(id));
    const outs = event.tensors.out.values[0];
    const dims = table[0].length;
    const selected = clamp(ui.token, 0, ids.length - 1);
    const counts = new Map();
    ids.forEach((id) => counts.set(id, (counts.get(id) || 0) + 1));
    const bound = Math.max(1e-6, ...table.flat().map((value) => Math.abs(Number(value) || 0)));
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const cells = (row) => row.map((value) => el("span", {
      class: "lookup-cell",
      style: `background:${heat(Number(value), bound)};color:${ink(Number(value), bound)}`,
      text: fmt(Number(value)),
    }));

    const tableRows = [];
    const tableCol = el("div", { class: "lookup-col" },
      el("div", { class: "quiet", text: `table  [${table.length}, ${dims}]` }));
    table.forEach((row, id) => {
      const used = counts.has(id);
      const copies = counts.get(id) || 0;
      const name = `${labels[id] || id}${copies > 1 ? ` ×${copies}` : ""}`;
      const button = el("button", {
        class: `lookup-row${used ? " used" : ""}${ids[selected] === id ? " on" : ""}`,
        type: "button",
        onclick: () => {
          const found = ids.findIndex((value) => value === id);
          if (found >= 0) emit.token(found);
        },
      }, el("span", { class: "lookup-name", text: name }), ...cells(row));
      tableRows.push(button);
      tableCol.append(button);
    });

    const outRows = [];
    const outCol = el("div", { class: "lookup-col" },
      el("div", { class: "quiet", text: `out  [1, ${ids.length}, ${dims}]` }));
    ids.forEach((id, index) => {
      const node = el("button", {
        class: `lookup-out-row${index === selected ? " on" : ""}`,
        type: "button",
        style: reduce ? null : `--copy-delay:${(index * 0.85).toFixed(2)}s`,
        onclick: () => emit.token(index),
      }, el("span", { class: "lookup-name", text: `${index} ${tokens[index] || ""}` }), ...cells(outs[index]));
      outRows.push(node);
      outCol.append(node);
    });

    const svg = svgEl("svg", { class: "lookup-svg", "aria-hidden": "true" });
    const board = el("div", { class: "lookup-board" }, tableCol, outCol, svg);
    const shared = [...counts.entries()].filter(([, copies]) => copies > 1)
      .map(([id, copies]) => `${labels[id] || id} is copied ${copies} times`);
    const caption = shared.length
      ? `Each id copies one table row into out. ${shared.join(". ")}. Nothing is multiplied.`
      : "Each id copies one table row into out. The row index is the id. Nothing is multiplied.";
    const root = el("div", { class: "picture" }, board, el("p", { class: "quiet", text: caption }));

    let drawn = "";
    const draw = () => {
      if (!board.isConnected) return;
      const box = board.getBoundingClientRect();
      if (box.width < 8 || box.height < 8) return;
      const key = `${box.width.toFixed(0)}x${box.height.toFixed(0)}:${selected}`;
      if (key === drawn) return;
      drawn = key;
      svg.replaceChildren();
      svg.setAttribute("viewBox", `0 0 ${box.width} ${box.height}`);
      ids.forEach((id, index) => {
        const source = tableRows[id];
        const target = outRows[index];
        if (!source || !target) return;
        const from = source.getBoundingClientRect();
        const to = target.getBoundingClientRect();
        const same = ids.map((value, place) => (value === id ? place : -1)).filter((place) => place >= 0);
        const spread = (same.indexOf(index) - (same.length - 1) / 2) * 6;
        const x1 = from.right - box.left;
        const y1 = from.top + from.height / 2 - box.top + spread;
        const x2 = to.left - box.left;
        const y2 = to.top + to.height / 2 - box.top;
        const pathId = `lookup-path-${index}`;
        svg.append(svgEl("path", {
          id: pathId,
          d: `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${(x1 + 40).toFixed(1)} ${y1.toFixed(1)}, ${(x2 - 40).toFixed(1)} ${y2.toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`,
          fill: "none",
          stroke: index === selected ? ACCENT : "#3d5c54",
          "stroke-width": index === selected ? 2.4 : 1.5,
          "stroke-linecap": "round",
        }));
        if (reduce) return;
        const dot = svgEl("circle", { r: index === selected ? 5 : 4, fill: ACCENT, class: "lookup-dot" });
        const motion = svgEl("animateMotion", {
          dur: "4.4s",
          repeatCount: "indefinite",
          begin: `${(index * 0.85).toFixed(2)}s`,
          keyPoints: "0;1;1",
          keyTimes: "0;0.16;1",
          calcMode: "linear",
        });
        const mpath = svgEl("mpath", {});
        mpath.setAttribute("href", `#${pathId}`);
        motion.append(mpath);
        dot.append(motion);
        svg.append(dot);
      });
    };
    const observer = new ResizeObserver(() => {
      if (!board.isConnected) observer.disconnect();
      else draw();
    });
    requestAnimationFrame(() => {
      if (!board.isConnected) return;
      observer.observe(board);
      draw();
    });
    return root;
  }

  function scalarRow(tensor, index) {
    const row = tensor.values[0][index];
    return Array.isArray(row) ? Number(row[0]) : Number(row);
  }

  function matrixBlock(title, rows, labels) {
    const dims = rows[0].length;
    const bound = Math.max(1e-6, ...rows.flat().map((value) => Math.abs(Number(value) || 0)));
    const columns = `grid-template-columns: 64px repeat(${dims}, minmax(0, 1fr))`;
    const grid = el("div", { class: "flow-grid" });
    grid.append(el("div", { class: "flow-row matrix-head", style: columns },
      el("span"),
      ...Array.from({ length: dims }, (_, index) => el("span", { class: "lookup-name", text: `d${index}` }))));
    rows.forEach((row, index) => {
      grid.append(el("div", { class: "flow-row", style: columns },
        el("span", { class: "lookup-name", text: `${index} ${labels[index] || ""}` }),
        ...row.map((value) => el("span", {
          class: "lookup-cell",
          style: `background:${heat(Number(value), bound)};color:${ink(Number(value), bound)}`,
          text: fmt(Number(value)),
        }))));
    });
    return el("div", { class: "flow-block" }, el("div", { class: "quiet", text: title }), grid);
  }

  function pairBlock(title, names, leftTitle, left, rightTitle, right) {
    const columns = "grid-template-columns: 72px minmax(0, 1fr) minmax(0, 1fr)";
    const grid = el("div", { class: "flow-grid" });
    grid.append(el("div", { class: "flow-row matrix-head", style: columns },
      el("span"),
      el("span", { class: "lookup-name", text: leftTitle }),
      el("span", { class: "lookup-name", text: rightTitle })));
    names.forEach((name, index) => {
      grid.append(el("div", { class: "flow-row", style: columns },
        el("span", { class: "lookup-name", text: `${index} ${name || ""}` }),
        el("span", { class: "lookup-cell", text: fmt(left[index]) }),
        el("span", { class: "lookup-cell", text: fmt(right[index]) })));
    });
    return el("div", { class: "flow-block" }, el("div", { class: "quiet", text: title }), grid);
  }

  function pictureScale(event, ui, emit) {
    const rows = event.tensors.inp.values[0].map((row) => row.map(Number));
    const normed = event.tensors.normed.values[0];
    const outs = event.tensors.out.values[0];
    const weight = event.tensors.weight.values;
    const names = tokensOf(event);
    const width = rows[0].length;
    const eps = Number(event.meta?.eps ?? 1e-5);
    const squares = rows.map((row) => row.map((value) => value * value));
    const means = squares.map((row) => row.reduce((sum, value) => sum + value, 0) / width);
    const rms = rows.map((_, index) => scalarRow(event.tensors.rms, index));
    const shape = `[1 × ${rows.length} × ${width}]`;
    const from = ui.from ? `From ${ui.from}` : "Arrived";
    const to = ui.to ? `Leaves for ${ui.to}` : "Leaves";
    return el("div", { class: "picture" },
      matrixBlock(`${from}   x   ${shape}`, rows, names),
      matrixStepRow("Square every entry.", "square", event, ui, emit, scaleMathSquare),
      matrixBlock(`x²   ${shape}`, squares, names),
      matrixStepRow(
        `Add each row, divide by ${width}, add ε = ${fmt(eps)}, then take the square root.`,
        "rms",
        event,
        ui,
        emit,
        scaleMathRms,
      ),
      pairBlock("That square root is the row's RMS", names, "mean of squares", means, "RMS", rms),
      matrixStepRow("Divide each row by its RMS.", "norm", event, ui, emit, scaleMathNorm),
      matrixBlock(`x / RMS   ${shape}`, normed, names),
      matrixStepRow(
        `Multiply every column by the gain:   ${weight.map((value) => fmt(Number(value))).join("   ")}`,
        "gain",
        event,
        ui,
        emit,
        scaleMathGain,
      ),
      matrixBlock(`${to}   y   ${shape}`, outs, names));
  }

  function matmulNames(event) {
    const names = {
      "block.0.attn.q": ["this token", "query", "query table"],
      "block.0.attn.k": ["this token", "key", "key table"],
      "block.0.attn.v": ["this token", "value", "value table"],
      "block.0.attn.out": ["joined heads", "update", "output table"],
      "block.0.mlp.gate": ["this token", "gate", "gate table"],
      "block.0.mlp.up": ["this token", "candidate", "candidate table"],
      "block.0.mlp.down": ["kept amount", "update", "output table"],
    };
    return names[event.module] || ["input", "output", "weights"];
  }

  function pictureMatmul(event, ui, emit) {
    const input = vectorAt(event.tensors.inp, ui.token);
    const weight = event.tensors.weight.values;
    const output = vectorAt(event.tensors.out, ui.token);
    const unit = clamp(ui.unit, 0, weight.length - 1);
    const row = weight[unit];
    const terms = row.map((value, index) => value * input[index]);
    const sum = terms.reduce((total, value) => total + value, 0);
    const [inputName, outputName, weightName] = matmulNames(event);
    const equation = `${outputName} ${unit} = ${row.map((value, index) => `${fmt(value)}×${fmt(input[index])}`).join(" + ")} = ${fmt(sum)}`;
    const bound = Math.max(...weight.flat().map((value) => Math.abs(value)));
    const grid = heatmap(
      weight,
      weight.map((_, index) => String(index)),
      input.map((_, index) => String(index)),
      unit,
      -1,
      (rowIndex) => emit.unit(rowIndex),
    );
    const combineHint = `Pick one row of the ${weightName}. The walk above multiplies that row with this token's numbers, pair by pair, and adds the results. That sum is one ${outputName} number.`;
    const kids = [
      el("p", { class: "quiet", text: combineHint }),
      el("p", { class: "eq", text: equation }),
      el("div", { class: "split" },
        el("div", {}, el("div", { class: "quiet", text: `${weightName}. Each row makes one ${outputName} number.` }), grid, legend()),
        el("div", { class: "cols" },
          columns(inputName, input, input.map((_, index) => String(index))),
          columns(outputName, output, output.map((_, index) => String(index))))),
    ];
    const grad = event.tensors.weight_grad;
    const updated = event.tensors.weight_updated;
    if (grad) {
      kids.push(el("div", { class: "quiet", text: "Gradient of the selected row this step" }));
      kids.push(columns("∂L/∂W", grad.values[unit], input.map((_, index) => `x${index}`)));
    }
    if (updated) {
      const delta = updated.values[unit].map((value, index) => value - weight[unit][index]);
      kids.push(el("div", { class: "quiet", text: "How far AdamW moved the selected row" }));
      kids.push(columns("ΔW", delta, input.map((_, index) => `x${index}`)));
    }
    return el("div", { class: "picture" }, kids);
  }

  function pictureRotate(event, ui, emit) {
    const labels = tokensOf(event);
    const degrees = event.meta.angle_deg || [];
    const head = ui.head;
    const positions = labels.length || event.tensors.q_in.shape[2];
    const cards = [];
    for (let index = 0; index < positions; index += 1) {
      const q0 = atHead(event.tensors.q_in, head, index);
      const q1 = atHead(event.tensors.q_out, head, index);
      const kHead = Math.min(head, event.tensors.k_in.shape[1] - 1);
      const k0 = atHead(event.tensors.k_in, kHead, index);
      const k1 = atHead(event.tensors.k_out, kHead, index);
      const span = Math.max(1e-3, ...[q0, q1, k0, k1].flat().map((value) => Math.abs(value)));
      const card = el("button", {
        class: `plane-card${index === ui.token ? " on" : ""}`,
        type: "button",
        onclick: () => emit.token(index),
      });
      card.append(planeSvg(140, 140, (svg) => {
        svg.setAttribute("aria-label", `Position ${labels[index] || index} rotated ${degrees[index] || 0} degrees`);
        axes(svg, 70, 70, 58);
        const draw = (vec, color) => {
          const [x, y] = project(vec[0], vec[1], 70, 70, 58, 1 / span);
          arrow(svg, 70, 70, x, y, color, 1.6);
        };
        draw(k0, "#3d4c60");
        draw(k1, NEG);
        draw(q0, "#3d4c60");
        draw(q1, ACCENT);
      }));
      card.append(el("p", { text: `${labels[index] || index}  ${fmt(degrees[index])}°` }));
      cards.push(card);
    }
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "Each card is one token. Gray arrows are before the turn. Colored arrows are after. Later tokens turn farther, and the arrow keeps its length." }),
      el("div", { class: "legend" },
        el("span", {}, el("i", { style: `background:${ACCENT}` }), "query, after"),
        el("span", {}, el("i", { style: `background:${NEG}` }), "key, after"),
        el("span", {}, el("i", { style: "background:#3d4c60" }), "before")),
      el("div", { class: "planes" }, cards));
  }

  function pictureCache(event, ui, emit) {
    const labels = event.meta.key_tokens || tokensOf(event);
    const before = event.meta.cached_before || 0;
    const head = Math.min(ui.head, event.tensors.k.shape[1] - 1);
    const keys = event.tensors.k.values[0][head];
    const values = event.tensors.v.values[0][head];
    const list = el("div", { class: "picture" });
    list.append(el("p", { class: "quiet", text: "Each row is one stored position. The key is what later queries match. The value is the content that can be passed on." }));
    list.append(el("div", { class: "dup-row" }, el("span", { text: "" }), el("span", { text: "key" }), el("span", { text: "value" })));
    keys.forEach((key, index) => {
      list.append(el("button", {
        class: `cache-row${index >= before ? " new" : ""}`,
        type: "button",
        onclick: () => emit.key(index),
      },
      el("span", { text: labels[index] || String(index) }),
      el("span", { text: `(${fmt(key[0])}, ${fmt(key[1])})` }),
      el("span", { text: `(${fmt(values[index][0])}, ${fmt(values[index][1])})` })));
    });
    return list;
  }

  function pictureDuplicate(event) {
    const labels = event.meta.key_tokens || tokensOf(event);
    const source = event.tensors.k_in.values[0][0];
    const heads = event.tensors.k_out.values[0];
    const columns = `grid-template-columns: 52px repeat(${heads.length + 1}, minmax(0, 1fr))`;
    const list = el("div", { class: "picture" });
    list.append(el("p", { class: "quiet", text: "The one key/value head is copied onto every query head. The numbers in each copy are the same." }));
    list.append(el("div", { class: "dup-row", style: columns },
      el("span", { text: "" }),
      el("span", { text: "KV head" }),
      ...heads.map((_, index) => el("span", { text: `head ${index}` }))));
    source.forEach((key, index) => {
      list.append(el("div", { class: "dup-row", style: columns },
        el("span", { text: labels[index] || String(index) }),
        el("span", { text: `(${fmt(key[0])}, ${fmt(key[1])})` }),
        ...heads.map((head) => el("span", { text: `(${fmt(head[index][0])}, ${fmt(head[index][1])})` }))));
    });
    return list;
  }

  function pictureGrid(event, ui, emit) {
    const qLabels = event.meta.query_tokens || tokensOf(event);
    const kLabels = event.meta.key_tokens || qLabels;
    const scores = matrixAt(event.tensors.scores, ui.head);
    const query = clamp(ui.token, 0, scores.length - 1);
    const key = clamp(ui.keyIndex, 0, scores[0].length - 1);
    const q = atHead(event.tensors.q, ui.head, query);
    const kHeads = event.tensors.k.values[0];
    const kHead = kHeads[Math.min(ui.head, kHeads.length - 1)];
    const selectedK = kHead[key];
    const dot = q[0] * selectedK[0] + q[1] * selectedK[1];
    const scale = event.meta.scale || (1 / Math.sqrt(2));
    const span = Math.max(1e-3, ...[q, ...kHead].flat().map((value) => Math.abs(value)));
    const board = planeSvg(280, 280, (svg) => {
      svg.setAttribute("aria-label", "Query and key arrows on a plane");
      axes(svg, 140, 140, 110);
      kHead.forEach((vec, index) => {
        const [x, y] = project(vec[0], vec[1], 140, 140, 110, 1 / span);
        svg.append(svgEl("circle", { cx: x, cy: y, r: index === key ? 5 : 3.5, fill: index === key ? POS : MUTED }));
        const text = svgEl("text", { x: x + 6, y: y - 6, fill: MUTED, "font-size": 11, "font-family": "Consolas, monospace" });
        text.textContent = kLabels[index] || String(index);
        svg.append(text);
      });
      const [x, y] = project(q[0], q[1], 140, 140, 110, 1 / span);
      arrow(svg, 140, 140, x, y, ACCENT, 2);
    });
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "Each cell is one match score. Pick a cell to see that question and that label." }),
      el("div", { class: "split" },
        el("div", {},
          heatmap(scores, qLabels, kLabels, query, key, (row, col) => { emit.token(row); emit.key(col); }),
          legend()),
        el("div", {},
          board,
          el("p", { class: "eq", text: `query dotted with key = ${fmt(q[0])}×${fmt(selectedK[0])} + ${fmt(q[1])}×${fmt(selectedK[1])} = ${fmt(dot)}` }),
          el("p", { class: "eq", text: `score = ${fmt(dot)} × ${fmt(scale)} = ${fmt(dot * scale)}` }))));
  }

  function pictureMask(event, ui, emit) {
    const qLabels = event.meta.query_tokens || tokensOf(event);
    const kLabels = event.meta.key_tokens || qLabels;
    const masked = matrixAt(event.tensors.out, ui.head);
    const query = clamp(ui.token, 0, masked.length - 1);
    return el("div", { class: "picture" },
      heatmap(masked, qLabels, kLabels, query, -1, (row) => emit.token(row)),
      legend(),
      el("p", { class: "quiet", text: "Rows are asking tokens. Columns are tokens they might read. A blocked cell is a later token, and the next step gives it no share." }));
  }

  function pictureBars(event, ui, emit) {
    const qLabels = event.meta.query_tokens || tokensOf(event);
    const kLabels = event.meta.key_tokens || qLabels;
    const scores = matrixAt(event.tensors.inp, ui.head);
    const probs = matrixAt(event.tensors.out, ui.head);
    const query = clamp(ui.token, 0, scores.length - 1);
    const scoreRow = scores[query];
    const probRow = probs[query];
    const items = scoreRow.map((value, index) => ({
      label: kLabels[index] || String(index),
      value: typeof value === "number" ? value : 0,
      index,
      blocked: value === null,
      title: value === null ? "blocked" : "",
    }));
    const probItems = probRow.map((value, index) => ({
      label: kLabels[index] || String(index),
      value: typeof value === "number" ? value : 0,
      index,
    }));
    const sum = probItems.reduce((total, item) => total + item.value, 0);
    return el("div", { class: "picture" },
      el("div", { class: "quiet", text: `Asking token ${qLabels[query] || query}. The scores become shares that add up to ${fmt(sum)}. A higher score gets a larger share. A blocked score stays at 0.` }),
      el("div", { class: "split" },
        el("div", {}, el("div", { class: "vcol-title", text: "Scores" }), horizontalBars(items, emit.key)),
        el("div", {}, el("div", { class: "vcol-title", text: "Probabilities" }), horizontalBars(probItems, emit.key))));
  }

  function pictureMix(event, ui) {
    const kLabels = event.meta.key_tokens || tokensOf(event);
    const weights = matrixAt(event.tensors.weights, ui.head);
    const query = clamp(ui.token, 0, weights.length - 1);
    const row = weights[query];
    const values = event.tensors.v.values[0][Math.min(ui.head, event.tensors.v.shape[1] - 1)];
    const parts = [];
    const lines = [];
    row.forEach((weight, index) => {
      const value = typeof weight === "number" ? weight : 0;
      if (value < 1e-4) return;
      const scaled = [value * values[index][0], value * values[index][1]];
      parts.push(scaled);
      lines.push(`${fmt(value)} × (${fmt(values[index][0])}, ${fmt(values[index][1])}) = (${fmt(scaled[0])}, ${fmt(scaled[1])})  ${kLabels[index] || index}`);
    });
    let x = 0;
    let y = 0;
    const joints = [[0, 0]];
    parts.forEach((part) => {
      x += part[0];
      y += part[1];
      joints.push([x, y]);
    });
    const span = Math.max(1e-3, ...joints.flat().map((value) => Math.abs(value)));
    const colors = [ACCENT, POS, NEG, "#d0d4dc", "#c48b8b"];
    const board = planeSvg(280, 280, (svg) => {
      svg.setAttribute("aria-label", "Value vectors added tip to tail");
      axes(svg, 140, 140, 110);
      for (let index = 0; index < joints.length - 1; index += 1) {
        const [x1, y1] = project(joints[index][0], joints[index][1], 140, 140, 100, 1 / span);
        const [x2, y2] = project(joints[index + 1][0], joints[index + 1][1], 140, 140, 100, 1 / span);
        arrow(svg, x1, y1, x2, y2, colors[index % colors.length], 2);
      }
      const [sx, sy] = project(x, y, 140, 140, 100, 1 / span);
      svg.append(svgEl("line", {
        x1: 140, y1: 140, x2: sx, y2: sy,
        stroke: INK, "stroke-width": 1.2, "stroke-dasharray": "4 3",
      }));
    });
    const out = atHead(event.tensors.out, ui.head, query);
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "Each allowed value is multiplied by its share. The scaled arrows are added end to end. The dashed arrow is the blend." }),
      el("div", { class: "split" },
        board,
        el("div", {},
          el("p", { class: "eq", text: `sum = (${fmt(out[0])}, ${fmt(out[1])})` }),
          ...lines.map((line) => el("p", { class: "contrib", text: line })))));
  }

  function pictureAdd(event, ui) {
    const labels = vectorAt(event.tensors.stream, ui.token).map((_, index) => `d${index}`);
    const kids = [
      el("p", { class: "quiet", text: "The selected token's old numbers are added to the update, slot by slot. The sum is the new list." }),
      el("div", { class: "cols" },
        columns("stream", vectorAt(event.tensors.stream, ui.token), labels),
        columns("update", vectorAt(event.tensors.delta, ui.token), labels),
        columns("sum", vectorAt(event.tensors.out, ui.token), labels)),
    ];
    if (event.tensors.out_grad) kids.push(columns("∂L/∂sum", vectorAt(event.tensors.out_grad, ui.token), labels));
    return el("div", { class: "picture" }, kids);
  }

  function silu(value) {
    return value / (1 + Math.exp(-value));
  }

  function pictureCurve(event, ui) {
    const input = vectorAt(event.tensors.inp, ui.token);
    const output = vectorAt(event.tensors.out, ui.token);
    const board = planeSvg(320, 180, (svg) => {
      svg.setAttribute("aria-label", "SiLU curve with this token's gate values");
      const x0 = -3;
      const x1 = 3;
      const yOf = (x) => 150 - ((silu(x) + 0.4) / 3.2) * 140;
      const xOf = (x) => 20 + ((x - x0) / (x1 - x0)) * 280;
      let d = "";
      for (let step = 0; step <= 60; step += 1) {
        const x = x0 + ((x1 - x0) * step) / 60;
        d += `${step ? "L" : "M"}${xOf(x).toFixed(1)},${yOf(x).toFixed(1)} `;
      }
      svg.append(svgEl("path", { d, fill: "none", stroke: ACCENT, "stroke-width": 1.8 }));
      svg.append(svgEl("line", { x1: 20, y1: yOf(0), x2: 300, y2: yOf(0), stroke: "#2c3848" }));
      input.forEach((value, index) => {
        svg.append(svgEl("circle", { cx: xOf(value), cy: yOf(value), r: 4, fill: index ? POS : NEG }));
      });
    });
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "The curve is the bend. Each dot is one gate number of the selected token, before and after." }),
      board,
      el("div", { class: "cols" },
        columns("gate before", input, input.map((_, index) => String(index))),
        columns("after SiLU", output, output.map((_, index) => String(index)))));
  }

  function pictureGate(event, ui) {
    const labels = vectorAt(event.tensors.gate, ui.token).map((_, index) => `i${index}`);
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "Each bent gate number multiplies the candidate number on the same axis. A gate near 0 shuts that part of the candidate off." }),
      el("div", { class: "cols" },
        columns("gate after SiLU", vectorAt(event.tensors.gate, ui.token), labels),
        columns("candidate", vectorAt(event.tensors.up, ui.token), labels),
        columns("product", vectorAt(event.tensors.out, ui.token), labels)));
  }

  function softmax(values, temperature) {
    const temp = Math.max(temperature, 1e-3);
    const scaled = values.map((value) => value / temp);
    const peak = Math.max(...scaled);
    const exps = scaled.map((value) => Math.exp(value - peak));
    const sum = exps.reduce((total, value) => total + value, 0);
    return exps.map((value) => value / sum);
  }

  function pictureLogits(event, ui, emit) {
    const labels = event.meta.vocab || [];
    const logits = vectorAt(event.tensors.logits, ui.token);
    const hidden = vectorAt(event.tensors.hidden, ui.token);
    const unit = clamp(ui.unit, 0, logits.length - 1);
    const row = event.tensors.table.values[unit];
    const dot = row.reduce((total, value, index) => total + value * hidden[index], 0);
    const probs = softmax(logits, 1);
    const best = probs.indexOf(Math.max(...probs));
    const items = logits.map((value, index) => ({
      label: labels[index] || String(index),
      value,
      index,
      marked: index === unit,
      chosen: index === best,
      title: `probability ${fmt(probs[index])}`,
    }));
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "Each bar is a score for one vocabulary token. A taller bar means a stronger lean toward that token. The outline is the comparison shown below." }),
      horizontalBars(items, emit.unit),
      el("p", { class: "eq", text: `${labels[unit] || unit} = ${row.map((value, index) => `${fmt(value)}×${fmt(hidden[index])}`).join(" + ")} = ${fmt(dot)}` }));
  }

  function pictureLoss(event, ui, emit) {
    const labels = tokensOf(event);
    const vocab = event.meta.vocab || [];
    const nll = event.meta.nll || [];
    const targets = event.meta.target_ids || [];
    const last = labels.length - 1;
    const token = clamp(ui.token, 0, Math.max(last, 0));
    const strip = el("div", { class: "chips" });
    labels.forEach((label, index) => {
      const score = index < nll.length ? `  ${fmt(nll[index])}` : "";
      strip.append(el("button", {
        class: `chip${index === token ? " on" : ""}`,
        type: "button",
        onclick: () => emit.token(index),
        text: `${label}${score}`,
      }));
    });
    if (token >= targets.length) {
      return el("div", { class: "picture" }, strip, el("p", { class: "empty", text: "This is the last position. It has no next token to score." }));
    }
    const logits = vectorAt(event.tensors.logits, token);
    const probs = softmax(logits, 1);
    const target = targets[token];
    const items = probs.map((value, index) => ({
      label: vocab[index] || String(index),
      value,
      index,
      marked: index === target,
    }));
    return el("div", { class: "picture" },
      el("div", { class: "quiet", text: "Each chip is one token, checked against the token that comes next. The number is the wrongness. The outline marks the true next token." }),
      strip,
      el("p", { class: "eq", text: `loss here = ${fmt(nll[token])}    full mean = ${fmt(event.meta.loss)}` }),
      horizontalBars(items));
  }

  function pictureSample(event, ui, emit) {
    const vocab = event.meta.vocab || [];
    const logits = event.tensors.logits.values.flat ? event.tensors.logits.values.flat(2) : event.tensors.logits.values;
    const vector = Array.isArray(logits[0]) ? logits.flat(2) : logits;
    const temperature = ui.temperature;
    const probs = softmax(vector.map(Number), temperature);
    const chosen = event.meta.chosen;
    const items = probs.map((value, index) => ({
      label: vocab[index] || String(index),
      value,
      index,
      chosen: index === chosen,
    }));
    const slider = el("input", { type: "range", min: "0.05", max: "2", step: "0.05", value: String(temperature), "aria-label": "Temperature" });
    const label = el("span", { text: `Temperature ${fmt(temperature)}` });
    const bars = horizontalBars(items);
    slider.addEventListener("input", () => {
      const next = Number(slider.value);
      emit.temperature(next);
      label.textContent = `Temperature ${fmt(next)}`;
      const nextProbs = softmax(vector.map(Number), next);
      bars.querySelectorAll(".hbar").forEach((bar, index) => {
        const fill = bar.querySelector(".hbar-fill");
        const num = bar.querySelector(".vnum");
        const max = Math.max(...nextProbs);
        fill.style.width = `${(nextProbs[index] / max) * 100}%`;
        num.textContent = fmt(nextProbs[index]);
      });
    });
    return el("div", { class: "picture" },
      el("p", { class: "quiet", text: "The last token's scores are adjusted by temperature, then turned into chances. One token is picked from those chances." }),
      el("div", { class: "field" }, label, slider, el("span", { text: `drawn: ${event.meta.chosen_label}` })),
      bars);
  }

  const PICTURES = {
    tokens: pictureTokens,
    lookup: pictureLookup,
    scale: pictureScale,
    matmul: pictureMatmul,
    rotate: pictureRotate,
    cache: pictureCache,
    duplicate: pictureDuplicate,
    grid: pictureGrid,
    mask: pictureMask,
    bars: pictureBars,
    mix: pictureMix,
    add: pictureAdd,
    curve: pictureCurve,
    gate: pictureGate,
    logits: pictureLogits,
    loss: pictureLoss,
    sample: pictureSample,
  };

  function headCount(event) {
    if (!event || !event.tensors) return 1;
    const tensor = event.tensors.q || event.tensors.q_in || event.tensors.scores || event.tensors.k_out || event.tensors.weights || event.tensors.k;
    if (!tensor || tensor.shape.length < 3 || tensor.shape[0] !== 1) return 1;
    return tensor.shape[1];
  }

  function sequenceRows(tensor, head) {
    if (!tensor || !tensor.shape) return null;
    const { shape, values } = tensor;
    if (shape.length === 3 && shape[0] === 1 && shape[2] > 1) return values[0];
    if (shape.length === 4 && shape[0] === 1) {
      const heads = values[0];
      return heads[clamp(head || 0, 0, heads.length - 1)];
    }
    return null;
  }

  function flowMatrix(title, tensor, labels, selected, head, onPick) {
    const rows = sequenceRows(tensor, head);
    if (!rows || rows.length < 2 || !Array.isArray(rows[0])) return null;
    const bound = Math.max(1e-6, ...rows.flat().map((value) => Math.abs(Number(value) || 0)));
    const grid = el("div", { class: "flow-grid" });
    rows.forEach((row, index) => {
      grid.append(el("button", {
        class: `flow-row${index === selected ? " on" : ""}`,
        type: "button",
        style: `grid-template-columns: 52px repeat(${row.length}, minmax(0, 1fr))`,
        onclick: () => onPick && onPick(index),
      },
      el("span", { class: "lookup-name", text: `${index} ${labels[index] || ""}` }),
      ...row.map((value) => el("span", {
        class: "lookup-cell",
        style: `background:${heat(Number(value), bound)};color:${ink(Number(value), bound)}`,
        text: fmt(Number(value)),
      }))));
    });
    const shape = tensor.shape.join("×");
    return el("div", { class: "flow-block" }, el("div", { class: "quiet", text: `${title}  [${shape}]` }), grid);
  }

  function num(value) {
    return value === null || value === undefined ? null : Number(value);
  }

  function finite(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function vec(values) {
    return `[${values.map((value) => (finite(value) ? fmt(value) : "blocked")).join(", ")}]`;
  }

  function mathLine(text) {
    return el("p", { class: "math-line", text });
  }

  function mathPos(lines) {
    return el("div", { class: "math-pos" }, lines);
  }

  function mathWrap(lines, inline) {
    return el("div", { class: inline ? "math-work math-work-inline" : "math-work" }, lines);
  }

  function mathStepLink(stepId, ui, emit) {
    const open = ui.mathOpen && ui.mathOpen(stepId);
    return el("button", {
      type: "button",
      class: "math-link",
      text: open ? "Hide math" : "Show math",
      onclick: () => emit.mathStep && emit.mathStep(stepId),
    });
  }

  function matrixStepRow(label, stepId, event, ui, emit, buildMath) {
    const open = ui.mathOpen && ui.mathOpen(stepId);
    const kids = [
      el("p", { class: "matrix-step" }, label, " ", mathStepLink(stepId, ui, emit)),
    ];
    if (open && buildMath) kids.push(buildMath(event));
    return el("div", { class: "matrix-step-block" }, kids);
  }

  function batchRows(tensor) {
    const { values, shape } = tensor;
    if (shape.length === 1) return [values.map(num)];
    if (shape.length === 2) return values.map((row) => row.map(num));
    return values[0].map((row) => (Array.isArray(row) ? row.map(num) : [num(row)]));
  }

  function plane(tensor, head) {
    if (tensor.shape.length <= 2) return batchRows(tensor);
    if (tensor.shape.length === 3) return batchRows(tensor);
    return tensor.values[0][head].map((row) => (Array.isArray(row) ? row.map(num) : [num(row)]));
  }

  function flat(tensor) {
    const out = [];
    const walk = (item) => {
      if (Array.isArray(item)) item.forEach(walk);
      else out.push(num(item));
    };
    walk(tensor.values);
    return out;
  }

  function dot(left, right) {
    return left.reduce((sum, value, index) => sum + value * right[index], 0);
  }

  function dotText(left, right) {
    return left.map((value, index) => `${fmt(value)}×${fmt(right[index])}`).join(" + ");
  }

  function workedTokens(event) {
    const pieces = event.meta.pieces || [];
    const ids = event.tensors.ids ? flat(event.tensors.ids) : pieces.map((piece) => piece.id);
    return mathWrap([
      mathLine(event.formula),
      mathLine(`Input text "${event.meta.text || ""}".`),
      ...pieces.map((piece) => mathLine(`${piece.label} → id ${piece.id}`)),
      mathLine(`Output ids [${ids.join(", ")}]`),
    ]);
  }

  function workedLookup(event) {
    const ids = flat(event.tensors.ids);
    const table = event.tensors.table.values;
    const out = batchRows(event.tensors.out);
    const vocab = event.meta.vocab || [];
    const lines = [mathLine(event.formula), mathLine("Each id copies one row of the table. Nothing is multiplied.")];
    ids.forEach((id, index) => {
      lines.push(mathPos([
        mathLine(`${index} ${vocab[id] || ""}  id ${id}`),
        mathLine(`table row ${id} = ${vec(table[id].map(Number))}`),
        mathLine(`output = ${vec(out[index])}`),
      ]));
    });
    return mathWrap(lines);
  }

  function scaleRows(event) {
    const rows = batchRows(event.tensors.inp);
    const outs = batchRows(event.tensors.out);
    const normed = batchRows(event.tensors.normed);
    const gain = event.tensors.weight.values.map(Number);
    const eps = Number(event.meta?.eps ?? 1e-5);
    const names = tokensOf(event);
    return { rows, outs, normed, gain, eps, names };
  }

  function scaleMathSquare(event) {
    const { rows, names } = scaleRows(event);
    const lines = rows.map((row, index) => {
      const squares = row.map((value) => value * value);
      return mathPos([
        mathLine(`${index} ${names[index] || ""}`),
        mathLine(`x = ${vec(row)}`),
        mathLine(`x² = ${vec(squares)}`),
      ]);
    });
    return mathWrap(lines, true);
  }

  function scaleMathRms(event) {
    const { rows, gain, eps, names } = scaleRows(event);
    const width = rows[0].length;
    const lines = rows.map((row, index) => {
      const squares = row.map((value) => value * value);
      const mean = squares.reduce((sum, value) => sum + value, 0) / width;
      const rms = Math.sqrt(mean + eps);
      return mathPos([
        mathLine(`${index} ${names[index] || ""}`),
        mathLine(`mean = (${squares.map(fmt).join(" + ")}) / ${width} = ${fmt(mean)}`),
        mathLine(`RMS = √(${fmt(mean)} + ${fmt(eps)}) = ${fmt(rms)}`),
      ]);
    });
    return mathWrap(lines, true);
  }

  function scaleMathNorm(event) {
    const { rows, eps, names, normed } = scaleRows(event);
    const width = rows[0].length;
    const lines = rows.map((row, index) => {
      const squares = row.map((value) => value * value);
      const mean = squares.reduce((sum, value) => sum + value, 0) / width;
      const rms = Math.sqrt(mean + eps);
      const divided = row.map((value) => value / rms);
      return mathPos([
        mathLine(`${index} ${names[index] || ""}`),
        mathLine(`x / RMS = ${vec(divided)}`),
        mathLine(`stored ≈ ${vec(normed[index])}`),
      ]);
    });
    return mathWrap(lines, true);
  }

  function scaleMathGain(event) {
    const { rows, outs, gain, eps, names, normed } = scaleRows(event);
    const lines = [mathLine(`gain (same every row) = ${vec(gain)}`)];
    rows.forEach((row, index) => {
      const gained = normed[index].map((value, axis) => value * gain[axis]);
      lines.push(mathPos([
        mathLine(`${index} ${names[index] || ""}`),
        mathLine(`x / RMS × gain = ${vec(gained)}`),
        mathLine(`output = ${vec(outs[index])}`),
      ]));
    });
    return mathWrap(lines, true);
  }

  function workedScale(event) {
    const { rows, outs, gain, eps, names } = scaleRows(event);
    const lines = [mathLine(event.formula)];
    rows.forEach((row, index) => {
      const squares = row.map((value) => value * value);
      const mean = squares.reduce((sum, value) => sum + value, 0) / row.length;
      const rms = Math.sqrt(mean + eps);
      const divided = row.map((value) => value / rms);
      const gained = divided.map((value, axis) => value * gain[axis]);
      lines.push(mathPos([
        mathLine(`${index} ${names[index] || ""}`),
        mathLine(`x = ${vec(row)}`),
        mathLine(`x² = ${vec(squares)}`),
        mathLine(`mean = (${squares.map(fmt).join(" + ")}) / ${row.length} = ${fmt(mean)}`),
        mathLine(`RMS = √(${fmt(mean)} + ${fmt(eps)}) = ${fmt(rms)}`),
        mathLine(`x / RMS = ${vec(divided)}`),
        mathLine(`× gain ${vec(gain)} = ${vec(gained)}`),
        mathLine(`output = ${vec(outs[index])}`),
      ]));
    });
    return mathWrap(lines);
  }

  function workedMatmul(event) {
    const inputs = batchRows(event.tensors.inp);
    const weight = event.tensors.weight.values.map((row) => row.map(Number));
    const outputs = batchRows(event.tensors.out);
    const names = tokensOf(event);
    const [inputName, outputName] = matmulNames(event);
    const combineLine = event.module === "block.0.attn.q"
      ? `Each ${outputName} number is one weight row multiply-and-add with that ${inputName}.`
      : `Each ${outputName} number is one weight row dotted with that ${inputName} row.`;
    const lines = [mathLine(event.formula), mathLine(combineLine)];
    inputs.forEach((input, index) => {
      const steps = [mathLine(`${index} ${names[index] || ""}  ${inputName} ${vec(input)}`)];
      weight.forEach((row, unit) => {
        steps.push(mathLine(`${outputName} ${unit} = ${dotText(row, input)} = ${fmt(dot(row, input))}`));
      });
      steps.push(mathLine(`output = ${vec(outputs[index])}`));
      lines.push(mathPos(steps));
    });
    return mathWrap(lines);
  }

  function workedRotate(event) {
    const names = tokensOf(event);
    const lines = [
      mathLine(event.formula),
      mathLine("x' = x cos θ − y sin θ,    y' = x sin θ + y cos θ."),
    ];
    const thetaAt = (index) => {
      const tensor = event.tensors.angles;
      if (tensor.shape.length === 1) return Number(tensor.values[index]);
      if (tensor.shape.length === 2) return Number(tensor.values[index][0]);
      return Number(tensor.values[0][index][0]);
    };
    [["q", "query"], ["k", "key"]].forEach(([prefix, title]) => {
      const src = event.tensors[`${prefix}_in`];
      const dst = event.tensors[`${prefix}_out`];
      const heads = src.shape[1];
      const seq = src.shape[2];
      for (let head = 0; head < heads; head += 1) {
        for (let index = 0; index < seq; index += 1) {
          const input = atHead(src, head, index).map(Number);
          const output = atHead(dst, head, index).map(Number);
          const theta = thetaAt(index);
          const cosine = Math.cos(theta);
          const sine = Math.sin(theta);
          lines.push(mathPos([
            mathLine(`${title} head ${head}, ${index} ${names[index] || ""}  θ = ${fmt(theta)}`),
            mathLine(`x' = ${fmt(input[0])}×${fmt(cosine)} − ${fmt(input[1])}×${fmt(sine)} = ${fmt(input[0] * cosine - input[1] * sine)}`),
            mathLine(`y' = ${fmt(input[0])}×${fmt(sine)} + ${fmt(input[1])}×${fmt(cosine)} = ${fmt(input[0] * sine + input[1] * cosine)}`),
            mathLine(`output = ${vec(output)}`),
          ]));
        }
      }
    });
    return mathWrap(lines);
  }

  function workedCache(event) {
    const names = event.meta.key_tokens || [];
    const lines = [mathLine(event.formula), mathLine("These are the rows the cache holds after this step.")];
    ["k", "v"].forEach((name) => {
      const tensor = event.tensors[name];
      const heads = tensor.shape.length >= 4 ? tensor.shape[1] : 1;
      for (let head = 0; head < heads; head += 1) {
        plane(tensor, head).forEach((row, index) => {
          lines.push(mathLine(`${name} head ${head}, ${index} ${names[index] || ""} ${vec(row)}`));
        });
      }
    });
    return mathWrap(lines);
  }

  function workedRepeat(event) {
    const names = event.meta.key_tokens || [];
    const lines = [mathLine(event.formula), mathLine("The single key/value head is copied onto every query head.")];
    ["k", "v"].forEach((prefix) => {
      const src = event.tensors[`${prefix}_in`];
      const dst = event.tensors[`${prefix}_out`];
      const copies = dst.shape[1];
      for (let head = 0; head < copies; head += 1) {
        const from = head % src.shape[1];
        for (let index = 0; index < src.shape[2]; index += 1) {
          const input = atHead(src, from, index).map(Number);
          const output = atHead(dst, head, index).map(Number);
          lines.push(mathLine(`${prefix} head ${head}, ${index} ${names[index] || ""} = head ${from} ${vec(input)} → ${vec(output)}`));
        }
      }
    });
    return mathWrap(lines);
  }

  function workedScores(event) {
    const scale = Number(event.meta.scale);
    const queries = event.meta.query_tokens || [];
    const keys = event.meta.key_tokens || [];
    const heads = event.tensors.q.shape[1];
    const lines = [mathLine(event.formula), mathLine("Dot the query with the key, then multiply by 1 / √head width.")];
    for (let head = 0; head < heads; head += 1) {
      const qRows = plane(event.tensors.q, head);
      const kRows = plane(event.tensors.k, head);
      const grid = plane(event.tensors.scores, head);
      qRows.forEach((query, i) => {
        const steps = [mathLine(`Head ${head}, query ${i} ${queries[i] || ""} ${vec(query)}`)];
        kRows.forEach((key, j) => {
          const stored = grid[i][j];
          steps.push(mathLine(`key ${j} ${keys[j] || ""}: (${dotText(query, key)}) × ${fmt(scale)} = ${finite(stored) ? fmt(stored) : "blocked"}`));
        });
        lines.push(mathPos(steps));
      });
    }
    return mathWrap(lines);
  }

  function workedMask(event) {
    const queries = event.meta.query_tokens || [];
    const keys = event.meta.key_tokens || [];
    const mask = event.tensors.mask.values;
    const heads = event.tensors.inp.shape.length === 4 ? event.tensors.inp.shape[1] : 1;
    const lines = [mathLine(event.formula), mathLine("Add the mask. A blocked cell stays blocked.")];
    for (let head = 0; head < heads; head += 1) {
      const scores = plane(event.tensors.inp, head);
      const out = plane(event.tensors.out, head);
      scores.forEach((row, i) => {
        const steps = [mathLine(`Head ${head}, query ${i} ${queries[i] || ""}`)];
        row.forEach((value, j) => {
          const added = mask[i][j];
          const blocked = !finite(added);
          const result = out[i][j];
          steps.push(mathLine(`${finite(value) ? fmt(value) : "blocked"} + ${blocked ? "blocked" : fmt(added)} = ${finite(result) ? fmt(result) : "blocked"}   key ${j} ${keys[j] || ""}`));
        });
        lines.push(mathPos(steps));
      });
    }
    return mathWrap(lines);
  }

  function workedSoftmax(event) {
    const queries = event.meta.query_tokens || [];
    const keys = event.meta.key_tokens || [];
    const heads = event.tensors.inp.shape.length === 4 ? event.tensors.inp.shape[1] : 1;
    const lines = [mathLine(event.formula), mathLine("Subtract the row max, exponentiate, and divide by the sum. Blocked cells stay at 0.")];
    for (let head = 0; head < heads; head += 1) {
      const rows = plane(event.tensors.inp, head);
      const outs = plane(event.tensors.out, head);
      rows.forEach((row, i) => {
        const finiteValues = row.filter(finite);
        const max = Math.max(...finiteValues);
        const exps = row.map((value) => (finite(value) ? Math.exp(value - max) : 0));
        const sum = exps.reduce((total, value) => total + value, 0);
        const steps = [mathLine(`Head ${head}, query ${i} ${queries[i] || ""}  max ${fmt(max)}  sum of exp ${fmt(sum)}`)];
        row.forEach((value, j) => {
          const result = outs[i][j];
          if (!finite(value)) {
            steps.push(mathLine(`key ${j} ${keys[j] || ""} blocked → ${fmt(result || 0)}`));
            return;
          }
          steps.push(mathLine(`key ${j} ${keys[j] || ""}: exp(${fmt(value)} − ${fmt(max)}) / ${fmt(sum)} = ${fmt(result)}`));
        });
        lines.push(mathPos(steps));
      });
    }
    return mathWrap(lines);
  }

  function workedMix(event) {
    const queries = event.meta.query_tokens || [];
    const heads = event.tensors.out.shape[1];
    const lines = [mathLine(event.formula), mathLine("Each output axis is the values on that axis, weighted by the softmax row.")];
    for (let head = 0; head < heads; head += 1) {
      const weights = plane(event.tensors.weights, head);
      const values = plane(event.tensors.v, head);
      const outs = plane(event.tensors.out, head);
      outs.forEach((output, i) => {
        const steps = [mathLine(`Head ${head}, query ${i} ${queries[i] || ""}`)];
        output.forEach((_, axis) => {
          const column = values.map((row) => row[axis]);
          steps.push(mathLine(`o${axis} = ${dotText(weights[i], column)} = ${fmt(dot(weights[i], column))}`));
        });
        steps.push(mathLine(`output = ${vec(output)}`));
        lines.push(mathPos(steps));
      });
    }
    return mathWrap(lines);
  }

  function workedAdd(event) {
    const stream = batchRows(event.tensors.stream);
    const delta = batchRows(event.tensors.delta);
    const out = batchRows(event.tensors.out);
    const names = tokensOf(event);
    const lines = [mathLine(event.formula), mathLine("Add the update onto the stream, one number at a time.")];
    stream.forEach((row, index) => {
      const steps = [mathLine(`${index} ${names[index] || ""}`)];
      row.forEach((value, axis) => {
        steps.push(mathLine(`${fmt(value)} + ${fmt(delta[index][axis])} = ${fmt(out[index][axis])}`));
      });
      steps.push(mathLine(`output = ${vec(out[index])}`));
      lines.push(mathPos(steps));
    });
    return mathWrap(lines);
  }

  function workedCurve(event) {
    const rows = batchRows(event.tensors.inp);
    const outs = batchRows(event.tensors.out);
    const names = tokensOf(event);
    const lines = [mathLine(event.formula), mathLine("SiLU(x) = x / (1 + e^(−x)).")];
    rows.forEach((row, index) => {
      const steps = [mathLine(`${index} ${names[index] || ""}  input ${vec(row)}`)];
      row.forEach((value, axis) => {
        const got = value / (1 + Math.exp(-value));
        steps.push(mathLine(`x${axis}: ${fmt(value)} / (1 + e^(−${fmt(value)})) = ${fmt(got)}`));
      });
      steps.push(mathLine(`output = ${vec(outs[index])}`));
      lines.push(mathPos(steps));
    });
    return mathWrap(lines);
  }

  function workedGate(event) {
    const gate = batchRows(event.tensors.gate);
    const up = batchRows(event.tensors.up);
    const out = batchRows(event.tensors.out);
    const names = tokensOf(event);
    const lines = [mathLine(event.formula), mathLine("Multiply the gate and the candidate, one axis at a time.")];
    gate.forEach((row, index) => {
      const steps = [mathLine(`${index} ${names[index] || ""}`)];
      row.forEach((value, axis) => {
        steps.push(mathLine(`${fmt(value)} × ${fmt(up[index][axis])} = ${fmt(out[index][axis])}`));
      });
      steps.push(mathLine(`output = ${vec(out[index])}`));
      lines.push(mathPos(steps));
    });
    return mathWrap(lines);
  }

  function workedLogits(event) {
    const hidden = batchRows(event.tensors.hidden);
    const table = event.tensors.table.values.map((row) => row.map(Number));
    const logits = batchRows(event.tensors.logits);
    const names = event.meta.tokens || [];
    const vocab = event.meta.vocab || [];
    const lines = [mathLine(event.formula), mathLine("Each logit is the hidden row dotted with one vocabulary row.")];
    hidden.forEach((row, index) => {
      const steps = [mathLine(`${index} ${names[index] || ""}  hidden ${vec(row)}`)];
      table.forEach((vocabRow, id) => {
        steps.push(mathLine(`${vocab[id] || id}: ${dotText(row, vocabRow)} = ${fmt(logits[index][id])}`));
      });
      steps.push(mathLine(`output = ${vec(logits[index])}`));
      lines.push(mathPos(steps));
    });
    return mathWrap(lines);
  }

  function workedLoss(event) {
    const rows = batchRows(event.tensors.logits);
    const targets = flat(event.tensors.targets);
    const nlls = flat(event.tensors.nll);
    const names = event.meta.tokens || [];
    const vocab = event.meta.vocab || [];
    const lines = [mathLine(event.formula), mathLine("Position t is scored against the token at t+1.")];
    targets.forEach((target, index) => {
      const row = rows[index];
      const max = Math.max(...row);
      const exps = row.map((value) => Math.exp(value - max));
      const sum = exps.reduce((total, value) => total + value, 0);
      const steps = [mathLine(`${index} ${names[index] || ""} → target ${vocab[target] || target}`)];
      row.forEach((value, id) => {
        const mark = id === target ? "  ← target" : "";
        steps.push(mathLine(`${vocab[id] || id}: exp(${fmt(value)} − ${fmt(max)}) / ${fmt(sum)} = ${fmt(exps[id] / sum)}${mark}`));
      });
      steps.push(mathLine(`−log(p) = ${fmt(nlls[index])}`));
      lines.push(mathPos(steps));
    });
    lines.push(mathLine(`loss = mean of those = ${fmt(Number(event.meta.loss))}`));
    return mathWrap(lines);
  }

  function workedSample(event) {
    const logits = flat(event.tensors.logits);
    const probs = flat(event.tensors.probs);
    const vocab = event.meta.vocab || [];
    const temperature = Number(event.meta.temperature);
    const lines = [mathLine(event.formula), mathLine(`Divide each logit by temperature ${fmt(temperature)}, then softmax.`)];
    logits.forEach((value, index) => {
      const scaled = temperature <= 1e-6 ? value : value / temperature;
      lines.push(mathLine(`${vocab[index] || index}: ${fmt(value)} / ${fmt(temperature)} = ${fmt(scaled)} → p ${fmt(probs[index])}`));
    });
    lines.push(mathLine(`Drawn token: ${event.meta.chosen_label}`));
    return mathWrap(lines);
  }

  function worked(event) {
    const kinds = {
      tokens: workedTokens,
      lookup: workedLookup,
      scale: workedScale,
      matmul: workedMatmul,
      rotate: workedRotate,
      cache: workedCache,
      duplicate: workedRepeat,
      grid: workedScores,
      mask: workedMask,
      bars: workedSoftmax,
      mix: workedMix,
      add: workedAdd,
      curve: workedCurve,
      gate: workedGate,
      logits: workedLogits,
      loss: workedLoss,
      sample: workedSample,
    };
    const build = kinds[event.visual];
    if (!build) return mathWrap([mathLine(event.formula || "This step has no separate arithmetic.")]);
    return build(event);
  }

  function howCell(value, hot) {
    const text = value === null || value === undefined ? "·" : (typeof value === "string" ? value : (finite(value) ? fmt(value) : "blocked"));
    return el("span", { class: `how-cell${hot ? " on" : ""}`, text });
  }

  function howRow(label, values, hot) {
    return el("div", { class: "how-row" },
      el("span", { class: "how-label", text: label }),
      ...values.map((value, index) => howCell(value, hot === index)));
  }

  function stepPlayer(steps) {
    if (!steps.length) return null;
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const root = el("div", { class: "how" });
    const count = el("span", { class: "quiet" });
    const text = el("p", { class: "how-text" });
    const body = el("div", { class: "how-body" });
    let index = 0;
    const show = () => {
      text.textContent = steps[index].text;
      body.replaceChildren(steps[index].node);
      count.textContent = `${index + 1} of ${steps.length}`;
    };
    const go = (next) => {
      index = (next + steps.length) % steps.length;
      show();
    };
    root.append(
      el("div", { class: "how-head" },
        el("strong", { text: "How the numbers do it" }),
        count,
        el("button", { type: "button", text: "Back", onclick: () => go(index - 1) }),
        el("button", { type: "button", text: "Next", onclick: () => go(index + 1) })),
      text,
      body,
    );
    show();
    if (!reduce) {
      const timer = window.setInterval(() => {
        if (!root.isConnected) window.clearInterval(timer);
        else go(index + 1);
      }, 1700);
    }
    return root;
  }

  function howSteps(event, ui) {
    const labels = event.meta.tokens || event.meta.query_tokens || event.meta.key_tokens || [];
    const token = clamp(ui.token || 0, 0, Math.max(labels.length - 1, 0));
    const name = labels[token] || String(token);
    const steps = [];
    const add = (text, node) => steps.push({ text, node });

    if (event.visual === "tokens") {
      const pieces = event.meta.pieces || [];
      pieces.forEach((piece, index) => {
        add(
          `${piece.label} is looked up in the list and becomes number ${piece.id}.`,
          el("div", { class: "how-row" }, howCell(piece.label, true), el("span", { text: "→" }), howCell(piece.id, true)),
        );
      });
      add(`The text is now the numbers ${pieces.map((piece) => piece.id).join(", ")}.`, howRow("numbers", pieces.map((piece) => piece.id)));
      return steps;
    }

    if (event.visual === "lookup") {
      const ids = idList(event.tensors.ids).map(Number);
      const table = event.tensors.table.values;
      const vocab = event.meta.vocab || [];
      ids.forEach((id, index) => {
        add(
          `${labels[index] || vocab[id] || id} has number ${id}, so the model copies row ${id} of the table.`,
          howRow(`row ${id}`, table[id].map(Number)),
        );
      });
      return steps;
    }

    if (event.visual === "scale") {
      const row = batchRows(event.tensors.inp)[token];
      const squares = row.map((value) => value * value);
      const mean = squares.reduce((sum, value) => sum + value, 0) / row.length;
      const eps = Number(event.meta?.eps ?? 1e-5);
      const size = Math.sqrt(mean + eps);
      const divided = row.map((value) => value / size);
      const gain = event.tensors.weight.values.map(Number);
      const out = batchRows(event.tensors.out)[token];
      add(`Start with the four numbers for ${name}.`, howRow(name, row));
      add("Square each number. A square is the number times itself.", howRow("squared", squares));
      add(`Add the squares and divide by 4. The average is ${fmt(mean)}.`, howRow("squared", squares));
      add(`Take the square root of that average, after adding a tiny safety amount. The size of the row is ${fmt(size)}.`, howRow(name, row));
      add("Divide every number by that size. The row keeps its pattern and gets a steady size.", howRow("steady", divided));
      add("Multiply each slot by its learned amount.", el("div", {}, howRow("steady", divided), howRow("amount", gain), howRow("result", out)));
      return steps;
    }

    if (event.visual === "matmul") {
      const input = vectorAt(event.tensors.inp, token).map(Number);
      const weight = event.tensors.weight.values;
      const unit = clamp(ui.unit, 0, weight.length - 1);
      const row = weight[unit].map(Number);
      const output = vectorAt(event.tensors.out, token).map(Number);
      const [inputName, outputName, weightName] = matmulNames(event);
      add(`These are the numbers for ${name}.`, howRow(inputName, input));
      add(`This learned row will make ${outputName} number ${unit}.`, howRow(weightName, row));
      let running = 0;
      row.forEach((value, index) => {
        const product = value * input[index];
        running += product;
        add(
          `Pair ${index + 1}: ${fmt(input[index])} times ${fmt(value)} is ${fmt(product)}. The running total is ${fmt(running)}.`,
          el("div", {}, howRow(inputName, input, index), howRow(weightName, row, index), howRow("pair result", row.map((item, slot) => (slot <= index ? item * input[slot] : null)))),
        );
      });
      add(`Add the pair results. ${outputName} number ${unit} is ${fmt(output[unit])}.`, howRow(outputName, output, unit));
      return steps;
    }

    if (event.visual === "rotate") {
      const degrees = event.meta.angle_deg || [];
      const before = atHead(event.tensors.q_in, ui.head, token).map(Number);
      const after = atHead(event.tensors.q_out, ui.head, token).map(Number);
      add(`${name} starts with query numbers ${fmt(before[0])} and ${fmt(before[1])}.`, howRow("before", before));
      add(`This token sits at place ${token}, so its arrow turns by about ${fmt(degrees[token] || 0)} degrees.`, howRow("before", before));
      add(`After the turn the query numbers are ${fmt(after[0])} and ${fmt(after[1])}. The arrow keeps its length.`, howRow("after", after));
      return steps;
    }

    if (event.visual === "cache") {
      const keys = event.tensors.k.values[0][0];
      keys.forEach((key, index) => {
        add(`Save the key for ${labels[index] || index}. Later tokens can reuse it.`, howRow("key", key.map(Number)));
      });
      return steps;
    }

    if (event.visual === "duplicate") {
      const source = event.tensors.k_in.values[0][0][token].map(Number);
      add(`The key for ${name} is ${fmt(source[0])}, ${fmt(source[1])}.`, howRow("key", source));
      add("Copy those same two numbers to head 0.", howRow("head 0", source));
      add("Copy those same two numbers to head 1. Nothing new is calculated.", howRow("head 1", source));
      return steps;
    }

    if (event.visual === "grid") {
      const key = clamp(ui.keyIndex, 0, (event.meta.key_tokens || labels).length - 1);
      const query = atHead(event.tensors.q, ui.head, token).map(Number);
      const keys = event.tensors.k.values[0][Math.min(ui.head, event.tensors.k.shape[1] - 1)];
      const keyRow = keys[key].map(Number);
      const keyName = (event.meta.key_tokens || labels)[key] || String(key);
      const scale = Number(event.meta.scale || 1 / Math.sqrt(2));
      let running = 0;
      add(`The question from ${name} is ${fmt(query[0])}, ${fmt(query[1])}.`, howRow("question", query));
      add(`The label from ${keyName} is ${fmt(keyRow[0])}, ${fmt(keyRow[1])}.`, howRow("label", keyRow));
      query.forEach((value, index) => {
        const product = value * keyRow[index];
        running += product;
        add(
          `Pair ${index + 1}: ${fmt(value)} times ${fmt(keyRow[index])} is ${fmt(product)}. The running total is ${fmt(running)}.`,
          el("div", {}, howRow("question", query, index), howRow("label", keyRow, index)),
        );
      });
      add(`The match is ${fmt(running)}. Divide by about 1.41, and the score is ${fmt(running * scale)}.`, howRow("score", [running * scale]));
      return steps;
    }

    if (event.visual === "mask") {
      const scores = matrixAt(event.tensors.inp, ui.head)[token];
      const out = matrixAt(event.tensors.out, ui.head)[token];
      scores.forEach((value, index) => {
        const blocked = !finite(out[index]);
        add(
          blocked
            ? `${labels[index] || index} comes later than ${name}, so that score is blocked.`
            : `${labels[index] || index} is allowed, so the score ${fmt(value)} stays.`,
          howRow("scores", out.map((item) => (finite(item) ? item : null)), index),
        );
      });
      return steps;
    }

    if (event.visual === "bars") {
      const scores = matrixAt(event.tensors.inp, ui.head)[token];
      const shares = matrixAt(event.tensors.out, ui.head)[token].map(Number);
      add(`These are the scores for ${name}. A blocked score cannot get a share.`, howRow("scores", scores));
      add("Turn the allowed scores into positive amounts. A higher score becomes a larger amount.", howRow("scores", scores));
      add("Divide each amount by the total. The shares add up to 1.", howRow("shares", shares));
      return steps;
    }

    if (event.visual === "mix") {
      const shares = matrixAt(event.tensors.weights, ui.head)[token].map((value) => (finite(value) ? value : 0));
      const values = event.tensors.v.values[0][Math.min(ui.head, event.tensors.v.shape[1] - 1)];
      const out = atHead(event.tensors.out, ui.head, token).map(Number);
      let x = 0;
      let y = 0;
      shares.forEach((share, index) => {
        const value = values[index].map(Number);
        x += share * value[0];
        y += share * value[1];
        add(
          `${labels[index] || index} has share ${fmt(share)}. Its value ${fmt(value[0])}, ${fmt(value[1])} is scaled by that share and added. The blend so far is ${fmt(x)}, ${fmt(y)}.`,
          el("div", {}, howRow("share", [share]), howRow("value", value), howRow("blend so far", [x, y])),
        );
      });
      add(`The finished blend for ${name} is ${fmt(out[0])}, ${fmt(out[1])}.`, howRow("blend", out));
      return steps;
    }

    if (event.visual === "add") {
      const stream = vectorAt(event.tensors.stream, token).map(Number);
      const delta = vectorAt(event.tensors.delta, token).map(Number);
      const out = vectorAt(event.tensors.out, token).map(Number);
      stream.forEach((value, index) => {
        add(
          `Slot ${index + 1}: ${fmt(value)} plus ${fmt(delta[index])} is ${fmt(out[index])}.`,
          el("div", {}, howRow("old", stream, index), howRow("update", delta, index), howRow("new", out, index)),
        );
      });
      return steps;
    }

    if (event.visual === "curve") {
      const input = vectorAt(event.tensors.inp, token).map(Number);
      const output = vectorAt(event.tensors.out, token).map(Number);
      input.forEach((value, index) => {
        add(
          `Gate number ${index + 1} is ${fmt(value)}. After the bend it is ${fmt(output[index])}.`,
          el("div", {}, howRow("before", input, index), howRow("after", output, index)),
        );
      });
      return steps;
    }

    if (event.visual === "gate") {
      const gate = vectorAt(event.tensors.gate, token).map(Number);
      const up = vectorAt(event.tensors.up, token).map(Number);
      const out = vectorAt(event.tensors.out, token).map(Number);
      gate.forEach((value, index) => {
        add(
          `Slot ${index + 1}: gate ${fmt(value)} times candidate ${fmt(up[index])} is ${fmt(out[index])}.`,
          el("div", {}, howRow("gate", gate, index), howRow("candidate", up, index), howRow("kept", out, index)),
        );
      });
      return steps;
    }

    if (event.visual === "logits") {
      const hidden = vectorAt(event.tensors.hidden, token).map(Number);
      const unit = clamp(ui.unit, 0, event.tensors.table.values.length - 1);
      const row = event.tensors.table.values[unit].map(Number);
      const vocab = event.meta.vocab || [];
      const score = vectorAt(event.tensors.logits, token)[unit];
      add(`These are the four numbers for ${name}.`, howRow("token", hidden));
      add(`Compare them with the row for ${vocab[unit] || unit}.`, howRow(vocab[unit] || "row", row));
      let running = 0;
      row.forEach((value, index) => {
        running += value * hidden[index];
        add(
          `Pair ${index + 1}: ${fmt(hidden[index])} times ${fmt(value)} is ${fmt(value * hidden[index])}. The running total is ${fmt(running)}.`,
          el("div", {}, howRow("token", hidden, index), howRow(vocab[unit] || "row", row, index)),
        );
      });
      add(`The score for ${vocab[unit] || unit} is ${fmt(score)}.`, howRow("score", [Number(score)]));
      return steps;
    }

    if (event.visual === "loss") {
      const targets = event.meta.target_ids || [];
      if (token >= targets.length) {
        add(`${name} is the last token, so there is no next token to check.`, howRow("checked", []));
        return steps;
      }
      const vocab = event.meta.vocab || [];
      const target = targets[token];
      const nll = (event.meta.nll || [])[token];
      add(`${name} should be followed by ${vocab[target] || target}.`, howRow("true next", [target]));
      add(`The wrongness for this guess is ${fmt(nll)}. A smaller number means the true token got a higher chance.`, howRow("wrongness", [Number(nll)]));
      return steps;
    }

    if (event.visual === "sample") {
      const probs = flat(event.tensors.probs);
      const vocab = event.meta.vocab || [];
      add("The last token's scores are turned into chances.", howRow("chance", probs));
      add(`One token is picked. This time the pick is ${event.meta.chosen_label}.`, howRow("chance", probs, event.meta.chosen));
      vocab.forEach((label, index) => {
        if (index === event.meta.chosen) add(`${label} was picked, with chance ${fmt(probs[index])}.`, howRow("chance", probs, index));
      });
      return steps;
    }

    return steps;
  }

  function render(host, event, ui, emit) {
    host.replaceChildren();
    if (!event || event.missing) {
      host.append(el("p", { class: "empty", text: event?.missing || "This run does not use this module." }));
      return;
    }
    const labels = event.meta.tokens || event.meta.query_tokens || event.meta.key_tokens || [];
    const selected = clamp(ui.token || 0, 0, Math.max((labels.length || 1) - 1, 0));
    const showBoards = event.visual !== "tokens" && event.visual !== "lookup" && event.visual !== "scale";
    if (showBoards) {
      const arrived = flowMatrix(
        ui.from ? `Arrived from ${ui.from}` : "Arrived",
        event.tensors.inp || event.tensors.stream || event.tensors.hidden || event.tensors.q_in,
        labels,
        selected,
        ui.head,
        emit.token,
      );
      if (arrived) host.append(arrived);
    }
    const how = stepPlayer(howSteps(event, ui));
    if (how) host.append(how);
    const picture = PICTURES[event.visual];
    host.append(picture ? picture(event, ui, emit) : el("p", { class: "empty", text: "No picture for this operation." }));
    if (showBoards) {
      const leaves = flowMatrix(
        ui.to ? `Leaves for ${ui.to}` : "Leaves",
        event.tensors.out || event.tensors.q_out || event.tensors.logits,
        labels,
        selected,
        ui.head,
        emit.token,
      );
      if (leaves) host.append(leaves);
    }
  }

  window.MiniViz = { render, headCount, worked };
}());
