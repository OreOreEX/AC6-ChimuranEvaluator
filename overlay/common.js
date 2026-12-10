// Shared client: initial /state load, then live updates from /events (SSE, auto-reconnect).
// Usage: AC6.connect({onState(latest, history, events), onTick(msg)})
window.AC6 = (function () {
  const OWN = "rgb(200,90,220)", ENEMY = "rgb(90,200,90)";

  function connect(h) {
    let es = null;
    function load() {
      fetch("/state", { cache: "no-store" })
        .then((r) => r.json())
        .then((s) => h.onState && h.onState(s.latest, s.history || [], s.events || []))
        .catch(() => {});
    }
    function open() {
      es = new EventSource("/events");
      es.onopen = () => { document.body.classList.remove("offline"); load(); };
      es.onmessage = (e) => { try { h.onTick(JSON.parse(e.data)); } catch (err) { console.error(err); } };
      es.onerror = () => { document.body.classList.add("offline"); };   // EventSource retries itself
    }
    open();
  }

  function pct(v) { return Math.round(v * 100) + "%"; }
  return { connect, pct, OWN, ENEMY };
})();
