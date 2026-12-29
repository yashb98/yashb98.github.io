(function () {
  var calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var chart = document.querySelector(".fp");

  // Every estimate starts on the zero line and moves out when the chart first
  // comes into view. Without this script the chart simply renders in place.
  if (chart && !calm && "IntersectionObserver" in window) {
    chart.querySelectorAll(".fp-row").forEach(function (row, index) {
      row.style.setProperty("--delay", index * 70 + "ms");
    });
    chart.classList.add("waiting");
    var observer = new IntersectionObserver(function (entries) {
      if (!entries[0].isIntersecting) return;
      chart.classList.remove("waiting");
      observer.disconnect();
    }, { rootMargin: "0px 0px -30% 0px" });
    observer.observe(chart);
  }

  // Experiment explorer: filter rows by outcome and text, and show seeds.
  var tools = document.querySelector(".fp-tools");
  if (chart && tools) {
    var kind = "all";
    var corpus = "both";
    var rows = Array.prototype.slice.call(chart.querySelectorAll(".fp-row"));
    var count = tools.querySelector(".fp-count");
    var press = function (buttons, active) {
      buttons.forEach(function (button) {
        button.setAttribute("aria-pressed", String(button === active));
      });
    };
    var matches = function (row) {
      if (kind === "all") return true;
      var cells = corpus === "both" ? [row.dataset.english, row.dataset.code] : [row.dataset[corpus]];
      return cells.indexOf(kind) !== -1;
    };
    var update = function () {
      var shown = 0;
      rows.forEach(function (row) {
        var visible = matches(row);
        row.hidden = !visible;
        if (visible) shown += 1;
      });
      chart.dataset.corpus = corpus;
      count.textContent = "Showing " + shown + " of " + rows.length + " changes";
    };
    var kinds = Array.prototype.slice.call(tools.querySelectorAll("[data-kind]"));
    var corpora = Array.prototype.slice.call(tools.querySelectorAll("[data-corpus]"));
    kinds.forEach(function (button) {
      button.addEventListener("click", function () {
        kind = button.dataset.kind;
        press(kinds, button);
        update();
      });
    });
    corpora.forEach(function (button) {
      button.addEventListener("click", function () {
        corpus = button.dataset.corpus;
        press(corpora, button);
        update();
      });
    });
    var seeds = tools.querySelector("#fp-seeds");
    seeds.addEventListener("click", function () {
      var on = seeds.getAttribute("aria-pressed") !== "true";
      seeds.setAttribute("aria-pressed", String(on));
      chart.classList.toggle("show-seeds", on);
    });
    tools.hidden = false;
    update();
  }

  // GB10 walkthrough: without this script all four stages stay visible.
  var stepper = document.querySelector("[data-stepper]");
  if (stepper) {
    var tablist = stepper.querySelector("[role=tablist]");
    var tabs = Array.prototype.slice.call(stepper.querySelectorAll("[role=tab]"));
    var panels = Array.prototype.slice.call(stepper.querySelectorAll("[role=tabpanel]"));
    var select = function (index, focus) {
      tabs.forEach(function (tab, i) {
        var active = i === index;
        tab.setAttribute("aria-selected", String(active));
        tab.tabIndex = active ? 0 : -1;
        panels[i].hidden = !active;
      });
      if (focus) tabs[index].focus();
    };
    tabs.forEach(function (tab, index) {
      tab.addEventListener("click", function () { select(index, false); });
      tab.addEventListener("keydown", function (event) {
        var step = event.key === "ArrowRight" ? 1 : event.key === "ArrowLeft" ? -1 : 0;
        if (!step) return;
        event.preventDefault();
        select((index + step + tabs.length) % tabs.length, true);
      });
    });
    tablist.hidden = false;
    stepper.classList.add("stepping");
    select(0, false);
  }

  var copy = document.querySelector(".copy-email");
  if (copy && navigator.clipboard && navigator.clipboard.writeText) {
    copy.hidden = false;
    copy.addEventListener("click", function () {
      var status = document.querySelector(".copy-status");
      navigator.clipboard.writeText(document.querySelector("a[href^='mailto:']").getAttribute("href").slice(7).split("?")[0])
        .then(function () { status.textContent = "Address copied."; })
        .catch(function () { status.textContent = "Select the email address above to copy it."; });
    });
  }

  // Call form: compose an email from the visitor's details.
  var form = document.getElementById("call-form");
  if (form) {
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      var data = new FormData(form);
      var name = data.get("name");
      var company = data.get("company");
      var body = "Hi Yash,\n\n" + data.get("topic") + "\n\nTimes that suit me:\n" + data.get("times") +
        "\n\n" + name + (company ? "\n" + company : "");
      window.location.href = "mailto:bishnoiyash274@gmail.com?subject=" +
        encodeURIComponent("Call with " + name) + "&body=" + encodeURIComponent(body);
    });
  }
})();

(() => {
  const panel = document.querySelector('#compare-runs');
  if (!panel) return;
  const data = JSON.parse(panel.querySelector('script').textContent);
  const menu = panel.querySelector('select');
  const chart = panel.querySelector('figure');
  const result = panel.querySelector('output');
  const include = (tag, text, parent) => {
    const node = document.createElement(tag);
    node.textContent = text;
    parent.append(node);
    return node;
  };
  function update() {
    const index = Number(menu.value);
    const prefix = index === 4;
    const weights = index === 5 || index === 6;
    const groups = [[0,1], [4,5], [2,3], [6,7], [9,10], [1,5], [0,4]];
    const rows = groups[index].map(i => data[i]);
    const [a,b] = rows;
    const labels = prefix ? ['Cache off','Cache on'] : weights ? [a.checkpoint,b.checkpoint] : ['1 in flight','4 in flight'];
    const fixed = weights ? a.concurrency + ' in flight' : a.checkpoint;
    chart.replaceChildren();
    include('figcaption', prefix ? '30 targets · Shared prompt · BF16 at 896 px'
      : fixed + ' · ' + a.long_edge_cap_px + ' px · 32 targets replayed twice',chart);
    const metrics = [['correct_per_s','Correct clicks per second',''],['p95_first_content_s','Time to first text · p95',' s'],['p95_completion_s','Time to completion · p95',' s']];
    for (const [key, title, unit] of metrics) {
      include('h3', title,chart);
      const highest = Math.max(...rows.map(r=>Number(r[key])));
      rows.forEach((r,i)=>{
        const line=include('div','',chart);
        include('span', labels[i],line);
        const bar=include('i','',line);
        bar.style.setProperty('--size',(100*Number(r[key])/highest)+'%');
        include('strong',Number(r[key]).toFixed(3)+unit,line);
      });
    }
    const delta = Math.round((b.p95_completion_s-a.p95_completion_s)*1000);
    result.textContent = labels[0]+' → '+labels[1]+'. Correct clicks went from '+a.correct+'/'+a.attempts+' to '+b.correct+'/'+b.attempts+'. Correct clicks per second rose to '+(b.correct_per_s/a.correct_per_s).toFixed(2)+'× the original rate. Completion p95 '+(delta<0?'fell':'rose')+' by '+Math.abs(delta)+' ms.';
  }
  menu.addEventListener('change',update);
  panel.querySelector('label').hidden=false;
  update();
})();
