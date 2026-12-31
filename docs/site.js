/* Shared behavior and charts for the site pages. No library.
   Every value drawn here comes from demo/site-data.js, the server's saved answers. Nothing here computes an
   engineering result; a level is only converted between dB and g so that it can be drawn. */
(function () {
  "use strict";
  var D = window.SITE_DATA;
  var still = window.matchMedia("(prefers-reduced-motion: reduce)");
  var narrow = window.matchMedia("(max-width: 1080px)");
  var NB = "\u00a0", NOW = 3;

  function all(sel, from) { return Array.prototype.slice.call((from || document).querySelectorAll(sel)); }
  var colors = {};
  function css(name) { return colors[name] || (colors[name] = getComputedStyle(document.documentElement).getPropertyValue(name).trim()); }

  /* ---------- menu, copy buttons ---------- */
  all(".menu-btn").forEach(function (button) {
    var menu = document.getElementById(button.getAttribute("aria-controls"));
    function set(open) {
      button.setAttribute("aria-expanded", String(open));
      menu.classList.toggle("open", open);
    }
    button.addEventListener("click", function () { set(button.getAttribute("aria-expanded") !== "true"); });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && menu.classList.contains("open")) { set(false); button.focus(); }
    });
    document.addEventListener("click", function (e) {
      if (!menu.contains(e.target) && e.target !== button) set(false);
    });
  });
  all("[data-copy]").forEach(function (button) {
    var label = button.textContent;
    button.addEventListener("click", function () {
      var source = document.getElementById(button.getAttribute("data-copy"));
      navigator.clipboard.writeText(source.textContent.trim()).then(function () {
        button.textContent = "Copied";
        setTimeout(function () { button.textContent = label; }, 1600);
      });
    });
  });

  /* ---------- developers: one saved call at a time ---------- */
  all(".calls").forEach(function (box) {
    var tabs = all('[role="tab"]', box);
    function show(tab, focus) {
      tabs.forEach(function (t) {
        var on = t === tab;
        t.setAttribute("aria-selected", String(on));
        t.tabIndex = on ? 0 : -1;
        document.getElementById(t.getAttribute("aria-controls")).hidden = !on;
      });
      if (focus) tab.focus();
    }
    tabs.forEach(function (tab, i) {
      tab.addEventListener("click", function () { show(tab); });
      tab.addEventListener("keydown", function (e) {
        var step = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key];
        if (e.key === "Home") step = -i;
        if (e.key === "End") step = tabs.length - 1 - i;
        if (step === undefined || e.altKey) return;  /* Alt and an arrow is the browser's own Back */
        e.preventDefault();
        show(tabs[(i + step + tabs.length) % tabs.length], true);
      });
    });
    function follow() {  /* a link can open one of the calls */
      var tab = tabs.filter(function (t) { return "#" + t.getAttribute("aria-controls") === location.hash; })[0];
      if (tab) { show(tab); box.scrollIntoView({ block: "start" }); }
    }
    show(tabs[0]);
    window.addEventListener("hashchange", follow);
    follow();
  });

  /* ---------- features: one at a time beside the index, or opened in place on a narrow screen ---------- */
  (function () {
    var entries = all(".feat");
    if (!entries.length) return;
    var phone = window.matchMedia("(max-width: 640px)"), whole = false, everything = document.querySelector(".show-all"), links = all(".index a"), pager = document.querySelector(".pager"), start = document.getElementById("vibration-severity"), current = entries.indexOf(start);  /* the clearest answer first */
    entries.forEach(function (entry) {
      entry.querySelector("h2 button").addEventListener("click", function () {
        if (!narrow.matches) return;
        var open = entry.classList.toggle("open");
        current = entries.indexOf(entry);
        this.setAttribute("aria-expanded", String(open));
        if (open) { draw(entry); history.replaceState(null, "", "#" + entry.id); }
      });
    });
    function layout() {
      if (narrow.matches && (location.hash || !phone.matches)) entries[current].classList.add("open");  /* a phone starts with the plain list */
      entries.forEach(function (entry, i) {
        var button = entry.querySelector("h2 button");
        entry.hidden = !narrow.matches && !whole && i !== current;
        if (narrow.matches) {
          button.removeAttribute("tabindex");
          button.setAttribute("aria-expanded", String(entry.classList.contains("open")));
        } else {
          button.setAttribute("tabindex", "-1");
          button.removeAttribute("aria-expanded");
        }
      });
      links.forEach(function (a) {
        if (a.hash === "#" + entries[current].id) a.setAttribute("aria-current", "true");
        else a.removeAttribute("aria-current");
      });
      [["prev", current - 1], ["next", current + 1]].forEach(function (p) {
        var a = pager.querySelector("." + p[0]), entry = entries[p[1]];
        a.style.visibility = entry ? "visible" : "hidden";
        if (entry) { a.href = "#" + entry.id; a.querySelector("span").textContent = entry.getAttribute("data-name"); }
      });
      draw(whole ? document : entries[current]);
    }
    everything.addEventListener("click", function () {
      whole = !whole;
      everything.setAttribute("aria-pressed", String(whole));
      everything.textContent = whole ? "Show one at a time" : "Show everything on one page";
      document.querySelector(".explore").classList.toggle("whole", whole);
      if (narrow.matches) entries.forEach(function (entry) { entry.classList.toggle("open", whole); });
      layout();
    });
    function follow(first) {
      var i = entries.findIndex(function (entry) { return "#" + entry.id === location.hash; });
      if (i < 0) {
        if (!location.hash) current = entries.indexOf(start);
        layout();
        return;
      }
      current = i;
      layout();
      var place = narrow.matches || whole ? entries[i] : document.querySelector(".explore");
      place.scrollIntoView({ block: "start" });
      if (!first && !narrow.matches) { var h = entries[i].querySelector("h2"); h.tabIndex = -1; h.focus({ preventScroll: true }); }
    }
    window.addEventListener("hashchange", function () { follow(false); });
    narrow.addEventListener("change", layout);
    follow(true);
  })();

  /* ---------- parts that a phone shows as one line ---------- */
  (function () {
    var phone = window.matchMedia("(max-width: 640px)"), parts = all("[data-fold]");
    if (!parts.length) return;
    function set(part, open) {
      part.classList.toggle("unfolded", open);
      part.querySelector("h2 button").setAttribute("aria-expanded", String(open));
      if (open) draw(part);
    }
    function layout() {
      parts.forEach(function (part) {
        var button = part.querySelector("h2 button");
        if (phone.matches) { button.removeAttribute("tabindex"); set(part, part.classList.contains("unfolded")); }
        else { button.tabIndex = -1; button.removeAttribute("aria-expanded"); }
      });
    }
    function follow() {
      var target = location.hash && document.getElementById(location.hash.slice(1)), part = target && target.closest("[data-fold]");
      if (!part || !phone.matches) return;
      set(part, true);
      target.scrollIntoView({ block: "start" });
    }
    parts.forEach(function (part) {
      part.querySelector("h2 button").addEventListener("click", function () { if (phone.matches) set(part, !part.classList.contains("unfolded")); });
    });
    phone.addEventListener("change", layout);
    window.addEventListener("hashchange", follow);
    layout();
    follow();
  })();

  if (!D) return;
  var M = D.measurements, shaft = D.machine.shaft_hz, reference = D.reference.iso_velocity;

  /* ---------- drawing ---------- */
  function el(tag, attrs, text) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text !== undefined) e.textContent = text;
    return e;
  }
  function board(host) {
    var height = Number(host.getAttribute("data-height")), w = Math.max(220, Math.round(host.clientWidth));
    var svg = el("svg", { width: w, height: height, viewBox: "0 0 " + w + " " + height, "aria-hidden": "true" });
    host.textContent = "";
    host.appendChild(svg);
    return {
      svg: svg, w: w, h: height,
      line: function (x1, y1, x2, y2, stroke, more) {
        svg.appendChild(el("line", Object.assign({ x1: x1, y1: y1, x2: x2, y2: y2, stroke: stroke }, more)));
      },
      text: function (x, y, value, anchor, cls) {
        svg.appendChild(el("text", { x: x, y: y, "text-anchor": anchor || "start", class: cls || "" }, value));
      },
      path: function (d, stroke, width, more) {
        var p = el("path", Object.assign({ d: d, fill: "none", stroke: stroke, "stroke-width": width, "stroke-linejoin": "round" }, more));
        svg.appendChild(p);
        return p;
      }
    };
  }
  /* one path through many samples: the lowest and the highest value of each pixel column */
  function trace(n, X, value, Y) {
    var d = "", col = null, lo, hi;
    function flush() { d += (d ? "L" : "M") + col + " " + Y(hi).toFixed(1) + (hi === lo ? "" : "L" + col + " " + Y(lo).toFixed(1)); }
    for (var i = 0; i < n; i++) {
      var x = Math.round(X(i)), v = value(i);
      if (x !== col) { if (col !== null) flush(); col = x; lo = hi = v; }
      else { if (v < lo) lo = v; if (v > hi) hi = v; }
    }
    flush();
    return d;
  }

  /* what the plots show; the demo changes it, the other pages keep the last measurement */
  var view = { linear: true };
  function settle(i) {
    view.i = i; view.wave = M[i].wave_mg; view.db = M[i].level_db10; view.line = M[i].lines_g[0];
    view.old = null; view.e = 1;  /* the wave being replaced, and how far the new one has come */
  }
  settle(NOW);
  function tone(i) { return css(i === NOW ? "--blue" : "--past"); }

  function waveform(host) {
    var b = board(host), L = 42, R = 4, T = 8, B = 30, top = 180;
    var pw = b.w - L - R, ph = b.h - T - B, n = view.wave.length;
    var X = function (i) { return L + i / (n - 1) * pw; }, Y = function (mg) { return T + (1 - mg / top) / 2 * ph; };
    [-0.1, 0, 0.1].forEach(function (g) {
      b.line(L, Y(g * 1000), b.w - R, Y(g * 1000), css("--rule-soft"));
      b.text(L - 8, Y(g * 1000) + 4, g === 0.1 ? "0.1 g" : g, "end");
    });
    if (view.i === NOW) {  /* the last measurement of the reference, on the same scale */
      b.path(trace(n, X, function (i) { return M[NOW - 1].wave_mg[i]; }, Y), css("--past"), 1.1, { opacity: 0.6 });
      b.text(b.w - R, T + ph - 2, "gray: 4 May, reference", "end");
    }
    var parts = (view.old ? [view.old, view] : [view]).map(function (shown, k) {
      var part = el("rect", { y: 0, height: b.h }), clip = el("clipPath", { id: "part" + k });
      clip.appendChild(part);
      b.svg.appendChild(clip);
      b.path(trace(n, X, function (i) { return shown.wave[i]; }, Y), tone(shown.i), 1.1, view.old && { "clip-path": "url(#part" + k + ")" });
      return part;
    });
    host.step = function () {
      var x = L + view.e * pw;
      if (!view.old) return;
      parts[0].setAttribute("x", x); parts[0].setAttribute("width", b.w - x);
      parts[1].setAttribute("width", x);
    };
    host.step();
    for (var t = 0; t <= 4; t++) b.text(L + t / 4 * pw, b.h - 8, t === 4 ? "0.2 s" : (t * 0.05).toFixed(2), t === 0 ? "start" : t === 4 ? "end" : "middle");
  }

  var peakAt = D.spectrum.peaks.map(function (hz) { return Math.round(hz * 10) - 1; });  /* the curve has a value every 0.1 Hz */
  function spectrum(host) {
    var b = board(host), L = 48, R = 6, T = 22, B = 30, last = 125;
    var pw = b.w - L - R, ph = b.h - T - B, lin = view.linear, top = lin ? 0.08 : -20, floor = lin ? 0 : -100;
    var X = function (hz) { return L + hz / last * pw; };
    var Y = function (v) { return T + (1 - (Math.max(v, floor) - floor) / (top - floor)) * ph; };
    var convert = function (db10, line) {  /* the server's curve is in dB below its highest line, whose amplitude it states in g */
      return lin ? line * Math.pow(10, db10 / 200) : db10 / 10 + 20 * Math.log10(line);
    };
    var level = function (i) { return convert(view.db[i], view.line); };
    var curve = function () { return trace(view.db.length, function (i) { return X((i + 1) / 10); }, level, Y); };
    (lin ? [0, 0.02, 0.04, 0.06, 0.08] : [-20, -40, -60, -80, -100]).forEach(function (v) {
      b.line(L, Y(v), b.w - R, Y(v), css("--rule-soft"));
      b.text(L - 8, Y(v) + 4, v === top ? (lin ? "0.08 g" : "-20 dB") : v, "end");
    });
    for (var hz = 0; hz <= last; hz += 25) if (hz !== 100 || b.w > 420) b.text(X(hz), b.h - 8, hz === last ? "125 Hz" : hz, hz === 0 ? "start" : hz === last ? "end" : "middle");
    for (var k = 1; k * shaft < last; k++) b.text(X(k * shaft), 12, k + "x", "middle");
    var line = b.path(curve(), tone(view.i), 1.5), point;
    /* where the same two lines stood in the reference */
    [0, 1].forEach(function (n) {
      var before = (M[0].lines_g[n] + M[1].lines_g[n] + M[2].lines_g[n]) / 3, y = Y(lin ? before : 20 * Math.log10(before)), x = X((n + 1) * shaft);
      b.line(x - 9, y, x + 9, y, css("--ink"), { "stroke-width": 2 });
      if (n === 0) b.text(x + 14, y + 4, "reference", "start", "an");
    });
    if (!host.hasAttribute("data-cursor")) {
      b.text(X(shaft) + 14, Y(view.line) + 12, D.spectrum.peaks[0].toFixed(1) + NB + "Hz, shaft speed", "start", "an");
      return;
    }
    var marks = el("g", {}), out = document.getElementById(host.getAttribute("data-cursor"));
    b.svg.appendChild(marks);
    host.moveTo = function (i) {
      i = host.at = Math.max(4, Math.min(view.db.length - 1, i));
      var f = (i + 1) / 10, now = M[view.i], n = peakAt.indexOf(i);  /* the chosen measurement, never a value on its way */
      var v = n < 0 ? convert(now.level_db10[i], now.lines_g[0]) : convert(0, now.lines_g[n]);  /* a listed line has its own amplitude */
      marks.textContent = "";
      for (var k = 1; k * f <= last && k <= 8; k++) {
        marks.appendChild(el("line", { x1: X(k * f), x2: X(k * f), y1: T, y2: b.h - B, stroke: css("--ink"), "stroke-width": 1, "stroke-dasharray": k === 1 ? "none" : "2 4", opacity: k === 1 ? 0.9 : 0.45 }));
      }
      point = el("circle", { cx: X(f), cy: Y(level(i)), r: 4, fill: css("--paper"), stroke: css("--ink"), "stroke-width": 1.75 });
      marks.appendChild(point);
      var words = f.toFixed(1) + NB + "Hz, " + (f / shaft).toFixed(2) + " times shaft speed, " + (lin ? v.toFixed(3) + NB + "g" : v.toFixed(0) + NB + "dB re 1" + NB + "g");
      host.setAttribute("aria-valuenow", f.toFixed(1));
      host.setAttribute("aria-valuetext", words);
      out.textContent = words;
    };
    host.moveTo(host.at === undefined ? peakAt[0] : host.at);
    host.step = function () { line.setAttribute("d", curve()); point.setAttribute("cy", Y(level(host.at))); };
    host.hzAt = function (clientX) { return (clientX - b.svg.getBoundingClientRect().left - L) / pw * last; };
  }
  all("[data-cursor]").forEach(function (host) {
    function point(e) { host.moveTo(Math.round(host.hzAt(e.clientX) * 10) - 1); }
    host.addEventListener("pointermove", function (e) { if (e.pointerType === "mouse" || e.buttons) point(e); });
    host.addEventListener("pointerdown", point);
    host.addEventListener("keydown", function (e) {
      var step = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 50, PageDown: -50, Home: -Infinity, End: Infinity }[e.key];
      if (!step || e.altKey) return;
      e.preventDefault();
      host.moveTo(host.at + step * (e.shiftKey ? 10 : 1));
    });
  });
  all("[data-goto]").forEach(function (button) {
    button.addEventListener("click", function () {
      document.getElementById(button.getAttribute("data-for")).moveTo(peakAt[button.getAttribute("data-goto")]);
    });
  });

  /* velocity at each measurement on a true time axis, over the zones of the machine class */
  function trend(host) {
    var b = board(host), z = D.severity.boundaries, top = 5;
    var L = 34, R = 24, T = 12, B = 28, pw = b.w - L - R, ph = b.h - T - B;
    var from = Date.UTC(2026, 1, 12), to = Date.UTC(2026, 11, 18);
    var X = function (iso) { return L + (new Date(iso) - from) / (to - from) * pw; }, Y = function (v) { return T + (1 - v / top) * ph; };
    [["A", 0, z.AB], ["B", z.AB, z.BC], ["C", z.BC, z.CD], ["D", z.CD, top]].forEach(function (s) {
      b.svg.appendChild(el("rect", { x: L, y: Y(s[2]) + 1, width: pw, height: Y(s[1]) - Y(s[2]) - 2, fill: css("--z" + s[0].toLowerCase()), opacity: 0.09 }));
      if (Y(s[1]) - Y(s[2]) > 13) b.text(b.w - R + 8, (Y(s[1]) + Y(s[2])) / 2 + 5, s[0], "start", "an");
      b.text(L - 8, Y(s[1]) + 4, s[1] || "0", "end");
    });
    var band = reference.band;
    b.svg.appendChild(el("rect", { x: L, y: Y(band.high), width: pw, height: Y(band.low) - Y(band.high), fill: css("--past"), opacity: 0.22 }));
    b.text(L + pw - 8, Y(reference.mean) + 5, "reference range, mean \u00b1 25" + NB + "%", "end");
    for (var m = 2; m < 12; m++) {  /* a tick where a month starts, its name in the middle */
      var middle = new Date(Date.UTC(2026, m, 15));
      b.line(X(Date.UTC(2026, m, 1)), b.h - B, X(Date.UTC(2026, m, 1)), b.h - B + 6, css("--past"));
      if (pw > 420 || m % 3 === 2) b.text(X(middle), b.h - 8, middle.toLocaleString("en", { month: "short", timeZone: "UTC" }), "middle");
    }
    M.forEach(function (p, i) {
      b.svg.appendChild(el("circle", { cx: X(p.acquired_at), cy: Y(p.iso_velocity), r: i === NOW ? 6.5 : 5, fill: css(i === NOW ? "--blue" : "--past"), stroke: "#fff", "stroke-width": 2 }));
    });
    b.text(X(M[NOW].acquired_at) - 13, Y(M[NOW].iso_velocity) + 5, "30" + NB + "Nov, " + M[NOW].iso_velocity.toFixed(2) + NB + "mm/s", "end", "an");
    b.text(2, 10, "mm/s");
  }

  function answer(step) { return D.answers.filter(function (a) { return a.step === step; })[0].result; }

  /* twelve readings, and the line through the estimated crossing with the slope the server returned */
  function limit(host) {
    var b = board(host), t = D.time_estimate, L = 34, R = 10, T = 24, B = 28, end = 26, top = 5;
    var r = answer("time_estimate");
    var pw = b.w - L - R, ph = b.h - T - B, last = t.weeks[t.weeks.length - 1], hit = last + r.rul;
    var X = function (w) { return L + w / end * pw; }, Y = function (v) { return T + (1 - v / top) * ph; };
    [0, 2, 4].forEach(function (v) { b.line(L, Y(v), b.w - R, Y(v), css("--rule-soft")); b.text(L - 8, Y(v) + 4, v, "end"); });
    [0, 10, 20].forEach(function (w) { b.text(X(w), b.h - 8, w ? w : "week 0", w ? "middle" : "start"); });
    b.line(L, Y(t.limit), b.w - R, Y(t.limit), css("--zd"), { "stroke-width": 2 });
    b.text(L + 2, Y(t.limit) - 8, "limit " + t.limit + " mm/s", "start", "an");
    b.line(X(last), Y(t.limit - r.estimated_rate * r.rul), X(hit), Y(t.limit), css("--ink"), { "stroke-width": 1.5, "stroke-dasharray": "5 4" });
    b.line(X(hit), Y(t.limit), X(hit), Y(0), css("--ink-3"), { "stroke-dasharray": "2 4" });
    b.text(X(hit) - 8, Y(0) - 9, "week " + hit.toFixed(1), "end", "an");
    t.readings.forEach(function (v, i) { b.svg.appendChild(el("circle", { cx: X(t.weeks[i]), cy: Y(v), r: 4, fill: css("--blue"), stroke: "#fff", "stroke-width": 1.5 })); });
  }

  /* hourly readings, and the server's low, middle and high value for each hour ahead. With data-kept the readings of
     those hours, which the server never received, are drawn over the band. */
  function forecast(host) {
    var b = board(host), f = D.forecast, r = answer("forecast"), n = f.history, from = Number(host.getAttribute("data-from")) || 0;
    var L = 34, R = 4, T = 10, B = 28, low = 1, top = 3, last = n + r.p50.length - 1, pw = b.w - L - R, ph = b.h - T - B;
    var X = function (h) { return L + (h - from) / (last - from) * pw; }, Y = function (v) { return T + (top - v) / (top - low) * ph; };
    var points = function (values, start) { return values.map(function (v, i) { return X(start + i).toFixed(1) + " " + Y(v).toFixed(1); }); };
    [1, 2, 3].forEach(function (v) { b.line(L, Y(v), b.w - R, Y(v), css("--rule-soft")); b.text(L - 8, Y(v) + 4, v, "end"); });
    for (var h = from; h < n; h += 24) {  /* a tick where a day starts */
      b.line(X(h), b.h - B, X(h), b.h - B + 6, css("--past"));
      if (pw > 420) b.text(X(h + 12), b.h - 8, "day " + (h / 24 + 1), "middle");
    }
    if (pw <= 420) b.text(L, b.h - 8, "last " + (n - from) / 24 + " days");
    b.svg.appendChild(el("path", { d: "M" + points(r.p90, n).concat(points(r.p10, n).reverse()).join("L") + "Z", fill: css("--blue"), opacity: 0.16 }));
    b.path("M" + points(f.readings.slice(from, n), from).join("L"), css("--past"), 1.4);
    b.path("M" + points(r.p50, n).join("L"), css("--blue"), 1.8, { "stroke-dasharray": "5 4" });
    b.line(X(n - 0.5), T, X(n - 0.5), b.h - B, css("--ink-3"), { "stroke-dasharray": "2 4" });
    b.text(b.w - R, b.h - 8, "next " + r.p50.length + NB + "h", "end", "an");
    if (host.hasAttribute("data-kept")) f.readings.slice(n).forEach(function (v, i) {
      b.svg.appendChild(el("circle", { cx: X(n + i), cy: Y(v), r: 2.6, fill: css("--ink") }));
    });
  }

  /* small forms for the home page, where the value is printed above them */
  function zones(host) {
    var b = board(host), z = D.severity.boundaries, top = 6, X = function (v) { return v / top * b.w; };
    [["A", 0, z.AB], ["B", z.AB, z.BC], ["C", z.BC, z.CD], ["D", z.CD, top]].forEach(function (s, i) {
      var gap = i ? 1 : 0;
      b.svg.appendChild(el("rect", { x: X(s[1]) + gap, y: 10, width: X(s[2]) - X(s[1]) - gap, height: 18, fill: css("--z" + s[0].toLowerCase()), opacity: s[0] === D.severity.zone ? 1 : 0.3 }));
      if (i) b.text(X(s[1]), 47, s[1], "middle");
    });
    b.text(b.w, 47, "mm/s", "end");
    b.line(X(D.severity.rms_velocity_mm_s), 2, X(D.severity.rms_velocity_mm_s), 36, css("--ink"), { "stroke-width": 2 });
  }
  function lines(host) {
    var b = board(host), level = M[NOW].level_db10, last = 125, foot = b.h - 22;
    var X = function (hz) { return hz / last * b.w; }, Y = function (v) { return 2 + (1 - v) * (foot - 2); };
    b.line(0, foot, b.w, foot, css("--rule"));
    b.path(trace(level.length, function (i) { return X((i + 1) / 10); }, function (i) { return Math.pow(10, level[i] / 200); }, Y), css("--blue"), 1.5);
    b.text(X(shaft), b.h - 5, "shaft speed", "middle", "an");
    b.text(b.w, b.h - 5, last + NB + "Hz", "end");
  }

  /* the zones of one machine class on a fixed scale: another class moves the zones, not the vibration */
  function scale(host, m, name) {
    var top = Number(host.getAttribute("data-top")) || 12, answer = M[m === undefined ? NOW : m].classes[name || "2-rigid"], z = answer.boundaries;
    if (!host.firstChild) {
      host.className = "zscale";
      host.innerHTML = '<div class="mk ref"></div><div class="mk"><b></b></div><div class="bar"><i>A</i><i>B</i><i>C</i><i>D</i></div>' +
        '<div class="ticks"><span>0</span><span></span><span></span><span></span><span class="u">mm/s</span></div><p class="key">Mean of the reference, ' + reference.mean.toFixed(2) + ' mm/s</p>';
      all(".bar i", host).forEach(function (i, n) { i.style.setProperty("--zone", "var(--z" + "abcd"[n] + ")"); });
    }
    var edges = [0, z.AB, z.BC, z.CD, top], pct = function (v) { return Math.min(100, v / top * 100) + "%"; };
    all(".bar i", host).forEach(function (i, n) { i.style.flex = "0 1 " + pct(edges[n + 1] - edges[n]); i.className = "ABCD"[n] === answer.zone ? "on" : ""; });
    all(".ticks span:not(.u)", host).forEach(function (s, n) { s.style.left = pct(edges[n]); s.textContent = edges[n]; });
    var ref = host.querySelector(".ref"), now = host.querySelector(".mk:not(.ref)");
    ref.style.left = pct(reference.mean);
    now.style.left = pct(answer.rms_velocity_mm_s);
    now.firstChild.textContent = answer.rms_velocity_mm_s.toFixed(2) + " mm/s";
  }

  var kinds = { waveform: waveform, spectrum: spectrum, trend: trend, limit: limit, forecast: forecast, zones: zones, lines: lines, scale: scale };
  function draw(from) {
    if (!D || !kinds) return;
    all("[data-plot]", from).forEach(plot);
  }
  function plot(host) { if (host.clientWidth) kinds[host.getAttribute("data-plot")](host); }
  draw();
  /* charts are measured in pixels and in the page's font; a zone scale is not, and follows the chosen class */
  var charts = all('[data-plot]:not([data-plot="scale"])');
  if ("ResizeObserver" in window) {
    var seen = new WeakMap(), watch = new ResizeObserver(function (changes) {
      changes.forEach(function (c) {
        var host = c.target, w = host.clientWidth;
        if (!w || seen.get(host) === w) return;
        seen.set(host, w);
        plot(host);
      });
    });
    charts.forEach(function (host) { seen.set(host, host.clientWidth); watch.observe(host); });
  }
  if (document.fonts) document.fonts.ready.then(function () { charts.forEach(plot); });

  /* ---------- the demo: choose a measurement and a machine class, everything follows ---------- */
  var bench = document.querySelector(".bench");
  if (bench) {
    var plots = all('[data-plot="waveform"], [data-plot="spectrum"]', bench), scaleHost = bench.querySelector('[data-plot="scale"]');
    var out = function (name) { return bench.querySelector('[data-out="' + name + '"]'); }, frame = 0;
    var picked = function (name) { return bench.querySelector('input[name="' + name + '"]:checked').value; };
    var paint = function () { plots.forEach(function (host) { kinds[host.getAttribute("data-plot")](host); }); };

    var words = function () {
      var i = Number(picked("measurement")), group = picked("group"), support = picked("support");
      var a = M[i].classes[group + "-" + support];
      out("velocity").textContent = M[i].iso_velocity.toFixed(2);
      out("zone").textContent = a.zone;
      out("zone").setAttribute("data-z", a.zone);
      out("zoneText").textContent = a.zone_description;
      all(".zones > div", bench).forEach(function (row) { row.classList.toggle("on", row.firstElementChild.textContent === a.zone); });
      out("change").textContent = i === NOW ? D.change.deltas.iso_velocity.delta_pct.toFixed(0) + NB + "% higher, not confirmed yet" : "Part of the reference";
      /* the zone never speaks for the change: when they disagree, the page says so */
      out("say").textContent = i !== NOW ? "A person declared this measurement as healthy, with two others. The server did not decide that."
        : "AB".indexOf(a.zone) < 0 ? "Both answers call for a closer look at this machine."
        : "The two answers differ. This class allows the level, but the vibration is still " + D.change.deltas.iso_velocity.delta_pct.toFixed(0) + NB + "% above this machine's own reference. Find out why before you rely on the zone.";
      out("call").innerHTML = "<b>assess_severity</b>(signal_id=\"m" + i + "\", rpm=1480.0, machine_group=" + group + ", support_type=\"" + support + "\")";
      scale(scaleHost, i, group + "-" + support);
    };
    /* Words and numbers change at once. The new wave replaces the old one from left to right: two recordings start
       at different shaft angles, so a blend of them would show a vibration nobody recorded. A new choice takes over
       from what is on the screen. */
    var change = function () {
      var i = Number(picked("measurement"));
      words();
      cancelAnimationFrame(frame);
      if (still.matches || i === view.i) { settle(i); paint(); return; }
      var to = M[i], db = view.db, line = view.line, cut = Math.round(view.e * to.wave_mg.length), begin = performance.now();
      view.old = { i: view.i, wave: view.old ? view.wave.slice(0, cut).concat(view.old.wave.slice(cut)) : view.wave };
      view.i = i; view.wave = to.wave_mg; view.e = 0;
      paint();
      (function step(now) {
        var p = Math.min(1, Math.max(0, (now - begin) / 420)), e = view.e = 1 - Math.pow(1 - p, 3);
        if (p === 1) { settle(i); paint(); return; }
        view.db = to.level_db10.map(function (v, n) { return db[n] + (v - db[n]) * e; });
        view.line = line + (to.lines_g[0] - line) * e;
        plots.forEach(function (host) { host.step(); });
        frame = requestAnimationFrame(step);
      })(begin);
    };
    all('input[name="measurement"]', bench).forEach(function (input) { input.addEventListener("change", change); });
    all('input[name="group"], input[name="support"]', bench).forEach(function (input) { input.addEventListener("change", words); });
    all('input[name="axis"]', bench).forEach(function (input) {
      input.addEventListener("change", function () { view.linear = picked("axis") === "linear"; paint(); });
    });
    change();  /* a browser can restore an earlier choice */
  }

  /* ---------- the calls behind the demo ---------- */
  all("[data-calls]").forEach(function (list) {
    D.calls.forEach(function (c) {
      var li = document.createElement("li"), b = document.createElement("b");
      b.textContent = c.tool;
      li.appendChild(b);
      li.appendChild(document.createTextNode("(" + Object.keys(c.arguments).map(function (k) { return k + "=" + JSON.stringify(c.arguments[k]); }).join(", ") + ")"));
      list.appendChild(li);
    });
  });
})();
