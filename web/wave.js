// The opening picture is a chart: every thread is one model. Its end height is quality on votes, its colour is the price rank.
const SPECTRUM = { dark: ["#34f5a4", "#22d3ee", "#3b82f6", "#8b5cf6", "#f0529c", "#ff8a4c"], light: ["#00a070", "#0891b2", "#2463eb", "#7c3aed", "#d6317f", "#e2571c"] };
const rgb = hex => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
function spectrum(theme, t) {
  const stops = SPECTRUM[theme], at = t * (stops.length - 1), i = Math.min(stops.length - 2, Math.floor(at)), a = rgb(stops[i]), b = rgb(stops[i + 1]);
  return a.map((v, k) => v + (b[k] - v) * (at - i));
}
const VERTEX = `
attribute float t, side, id, end; attribute vec3 color; uniform float time, width, reveal, mode, focus, dpr; uniform vec4 box; varying vec3 c; varying float s, a;
float path(float u, float k) {
  float wave = (k - .5) * 1.5 + .30 * sin(u * 4.2 + time * .30 + k * 2.6) + .10 * sin(u * 9. - time * .22 + k * 6.);
  float knot = .05 * sin(time * .35), inn = smoothstep(.0, .52, u), out_ = smoothstep(.50, 1., u);
  return mix(mix(wave * box.y + box.x, knot + box.z, inn), end * box.w, out_);
}
void main() {
  float u = mode > 1.5 ? fract(t + time * (.035 + .02 * side)) : t, y = path(u, id);
  float on = focus < 0. ? 1. : (abs(focus - id) < .001 ? 1.6 : .22);
  float swell = .35 + .65 * sin(u * 3.1416 + id * 9.) * sin(u * 3.1416 + id * 9.);
  gl_Position = vec4(u * 2. - 1., mode > 1.5 ? y : y + side * width * (mode < .5 ? swell : 1.), 0., 1.);
  gl_PointSize = (2. + 2.5 * fract(id * 37. + t * 11.)) * dpr;
  c = color; s = side; a = on * smoothstep(0., .10, u) * smoothstep(reveal, reveal - .15, u);
}`;
const FRAGMENT = `
precision highp float; uniform float mode, glow, solid; varying vec3 c; varying float s, a;
void main() {
  float k = mode < .5 ? exp(-s * s * 5.) * glow : mode < 1.5 ? 1. - s * s : max(0., 1. - 2. * length(gl_PointCoord - .5));
  float alpha = k * a * (mode < .5 ? 1. : mode < 1.5 ? .75 : 1.);
  gl_FragColor = vec4((mode > 1.5 && solid < .5 ? mix(c, vec3(1.), .7) : c) * alpha, alpha * solid);
}`;
/** threads: [{name, price (rank 0..1), y (-1..1)}]. Returns the canvas with .paint() for a theme change and .ends for the labels. */
function wave(threads, pointed) {
  const el = h("canvas", { class: "wave", "aria-hidden": "true" }), gl = el.getContext("webgl", { alpha: true, antialias: true, powerPreference: "low-power" });
  if (!gl) { el.classList.add("still"); return el; }
  const program = gl.createProgram();
  for (const [kind, code] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) { const s = gl.createShader(kind); gl.shaderSource(s, code); gl.compileShader(s); gl.attachShader(program, s); }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) { el.classList.add("still"); return el; }
  gl.useProgram(program); gl.enable(gl.BLEND);
  const STEPS = 110, DOTS = 9, n = threads.length, size = 7, names = ["t", "side", "id", "end", "color"], u = Object.fromEntries(["time", "width", "reveal", "mode", "focus", "dpr", "box", "glow", "solid"].map(k => [k, gl.getUniformLocation(program, k)]));
  const strips = gl.createBuffer(), dots = gl.createBuffer(), id = i => (i + 0.5) / n;
  let theme = "dark", focus = -1, raf = 0, began = performance.now(), seen = true, W = 0, clock = 9, sharp = 1, tired = false, gaps = [], last = 0;
  const still = matchMedia("(prefers-reduced-motion: reduce)");
  function paint(next = theme) {
    theme = next;
    const line = [], spots = [];
    threads.forEach((m, i) => {
      const c = spectrum(theme, m.price);
      for (let j = 0; j <= STEPS; j++) for (const side of [-1, 1]) { const v = [j / STEPS, side, id(i), m.y, ...c]; if (!j && side < 0 && i) line.push(...v); line.push(...v); if (j === STEPS && side > 0 && i < n - 1) line.push(...v); }
      for (let j = 0; j < DOTS; j++) spots.push((j * 0.618 + i * 0.377) % 1, ((j * 7 + i * 3) % 10) / 5 - 1, id(i), m.y, ...c);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, strips); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(line), gl.STATIC_DRAW); strips.count = line.length / size;
    gl.bindBuffer(gl.ARRAY_BUFFER, dots); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(spots), gl.STATIC_DRAW); dots.count = spots.length / size;
    once();
  }
  function use(buffer) {
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    let at = 0;
    for (const k of names) { const a = gl.getAttribLocation(program, k), w = k === "color" ? 3 : 1; gl.enableVertexAttribArray(a); gl.vertexAttribPointer(a, w, gl.FLOAT, false, size * 4, at * 4); at += w; }
  }
  // Where the threads start, meet and end. Phones have the picture below the text, so it sits level there.
  // In a short window the buttons reach further down, so the picture sits lower and narrower.
  const TALL = [-0.6, 0.31, -0.34, 0.86], SHORT = [-0.735, 0.2, -0.6, 0.86], LOW = 640, HIGH = 900;
  const box = () => { const k = Math.max(0, Math.min(1, (HIGH - el.clientHeight) / (HIGH - LOW))); return W > 900 ? TALL.map((v, i) => v + (SHORT[i] - v) * k) : [0, 0.62, 0, 0.9]; };
  function frame(now) {
    const dpr = Math.min(1.5, devicePixelRatio) * sharp, w = Math.round(el.clientWidth * dpr), t = Math.round(el.clientHeight * dpr), dark = theme === "dark";
    if (!w) return;
    if (el.width !== w || el.height !== t) { el.width = w; el.height = t; }
    W = el.clientWidth;
    gl.viewport(0, 0, w, t); gl.clear(gl.COLOR_BUFFER_BIT);
    gl.blendFunc(gl.ONE, dark ? gl.ONE : gl.ONE_MINUS_SRC_ALPHA);
    const time = still.matches ? 9 : (now - began) / 1000;
    clock = time + 9; gl.uniform1f(u.time, clock); gl.uniform1f(u.reveal, still.matches ? 2 : Math.min(2, time * 0.75)); gl.uniform1f(u.focus, focus < 0 ? -1 : id(focus)); gl.uniform1f(u.dpr, dpr); gl.uniform4f(u.box, ...box()); gl.uniform1f(u.solid, dark ? 0 : 1);
    use(strips);
    gl.uniform1f(u.mode, 0); gl.uniform1f(u.width, 0.19); gl.uniform1f(u.glow, dark ? 0.075 : 0.07); gl.drawArrays(gl.TRIANGLE_STRIP, 0, strips.count);
    gl.uniform1f(u.mode, 1); gl.uniform1f(u.width, 1.5 * Math.max(1, dpr) / t); gl.drawArrays(gl.TRIANGLE_STRIP, 0, strips.count);
    use(dots); gl.uniform1f(u.mode, 2); gl.drawArrays(gl.POINTS, 0, dots.count);
  }
  // Slow graphics first get fewer pixels, then a picture that stands still once its entrance is over.
  const SLOW = 45;  // ms between frames; phones that save power run at 33
  function pace(now) {
    if (now - last < 1000) gaps.push(now - last);
    last = now;
    if (gaps.length < 15) return;
    const middle = gaps.sort((a, b) => a - b)[7]; gaps = [];
    if (middle > SLOW) { if (sharp > 0.6) sharp = 0.6; else if (now - began > 2500) { tired = true; sharp = 1; frame(now); } }
  }
  const loop = now => { frame(now); pace(now); raf = seen && el.isConnected && !still.matches && !tired ? requestAnimationFrame(loop) : 0; };
  const once = () => { if (!raf) raf = requestAnimationFrame(loop); };
  new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen) once(); }).observe(el);
  new ResizeObserver(once).observe(el);
  // The same curve as path() in VERTEX, so that the pointer finds the thread it is on.
  const ease = (a, b, x) => { const k = Math.max(0, Math.min(1, (x - a) / (b - a))); return k * k * (3 - 2 * k); }, blend = (a, b, k) => a + (b - a) * k;
  function height(i, x) {
    const k = id(i), [mid, tall, knot, end] = box(), swing = (k - .5) * 1.5 + .30 * Math.sin(x * 4.2 + clock * .30 + k * 2.6) + .10 * Math.sin(x * 9 - clock * .22 + k * 6);
    return (1 - blend(blend(swing * tall + mid, .05 * Math.sin(clock * .35) + knot, ease(0, .52, x)), threads[i].y * end, ease(.5, 1, x))) / 2 * el.clientHeight;
  }
  const top = i => (1 - threads[i].y * box()[3]) / 2 * el.clientHeight;
  const REACH = 44;  // pixels between the pointer and the nearest thread
  let fade = 0;
  const clear = () => { focus = -1; pointed(-1); once(); };
  const find = e => {
    clearTimeout(fade);
    const r = el.getBoundingClientRect(), x = (e.clientX - r.left) / r.width, off = i => Math.abs(height(i, x) - e.clientY + r.top);
    let best = 0; for (let i = 1; i < n; i++) if (off(i) < off(best)) best = i;
    if (off(best) > REACH) { if (focus >= 0) clear(); return; }
    focus = best; pointed(best, e); once();
  };
  el.addEventListener("pointermove", find);
  el.addEventListener("pointerdown", find);
  el.addEventListener("pointerleave", e => { if (e.pointerType === "touch") fade = setTimeout(clear, 3500); else clear(); });
  return Object.assign(el, { paint, top });
}
