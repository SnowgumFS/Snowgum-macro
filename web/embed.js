/* Snowgum macro dashboard: embed loader for a Squarespace Code Block (or any web page).
   Usage on the page:
     <div id="snowgum-macro"></div>
     <script src="https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/web/embed.js"></script>
   It loads the APPROVED page design (the release named in RELEASE below) from the same repository into an isolated iframe (so the site's styles and the dashboard's
   styles cannot clash) and sizes the iframe to its content. The dashboard itself fetches docs/data/dashboard.json from main, which
   the GitHub Actions refresh through the day, so data stay current while the design stays fixed. To approve a new design: tag it (or note its commit), then
   change RELEASE (steps in docs/INSTALL_SQUARESPACE.md). To go back: put the earlier tag here. Nothing is stored in Squarespace except these two lines. */
(function () {
  var RELEASE = "42af69db8d9b2a1038bd4d8c1e45eea4aaabd58a";   // design of 22 Dec 2026, release 5.2 (before it: 38e0ebc2fabfb589bb7f89d159f2e79690f2affd, release 5; bc543cd1608f69af5372d579e008a6dfa0c24607, release 4)
  var host = document.getElementById("snowgum-macro");
  if (!host) { host = document.createElement("div"); document.currentScript.parentNode.insertBefore(host, document.currentScript); }
  var RAW = "https://raw.githubusercontent.com/SnowgumFS/Snowgum-macro/", sources = [];
  // GitHub's raw file server first, the jsDelivr CDN as the fallback.
  function from(release) { return [RAW + release + "/docs/dashboard.html", "https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@" + release + "/docs/dashboard.html"]; }
  var f = document.createElement("iframe");
  f.title = "Snowgum macro dashboard";
  f.style.cssText = "width:100%;border:0;display:block;min-height:900px";
  f.setAttribute("loading", "lazy");
  host.appendChild(f);
  function load(i) {
    fetch(sources[i], { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.text();
    }).then(function (html) {
      if (html.indexOf("snowgum") < 0 && html.indexOf("Snowgum") < 0) throw new Error("unexpected content");
      f.srcdoc = html;
    }).catch(function (e) {
      if (i + 1 < sources.length) return load(i + 1);
      host.innerHTML = "<p style='font:14px sans-serif'>The macro dashboard could not be loaded (" + String(e.message || e) + "). Please refresh later.</p>";
    });
  }
  function go(release) { sources = release && release !== RELEASE ? from(release).concat(from(RELEASE)) : from(RELEASE); load(0); }
  // A browser may keep this file for days. So the RELEASE line is also read fresh from main (within about 5 minutes of a change): a new
  // design, or a return to the old one, then reaches every visitor. If that takes over 2.5 seconds or fails, the release named above is used.
  if (host.getAttribute("data-src")) { sources = [host.getAttribute("data-src")]; load(0); }
  else {
    var done = false, start = function (release) { if (!done) { done = true; go(release); } };
    setTimeout(start, 2500);
    fetch(RAW + "main/web/embed.js", { cache: "no-store" }).then(function (r) { return r.ok ? r.text() : ""; })
      .then(function (t) { var m = /RELEASE = "([0-9a-f]{40}|v\d+\.\d+\.\d+)"/.exec(t); start(m && m[1]); }).catch(function () { start(); });
  }
  // Counts which cards are opened and whether the page is printed, using the site's own Google Analytics if it is there. Nothing is stored, no
  // cookie is set and nothing about the visitor is read: only a fixed event name and the card's name are passed on. Without analytics it does nothing.
  var ITEMS = { card_open: ["gdp", "tay", "mct", "sah"], print: ["page"] };
  function count(kind, item) {
    try {
      if (!Object.prototype.hasOwnProperty.call(ITEMS, kind) || ITEMS[kind].indexOf(item) < 0) return;
      if (typeof window.gtag === "function") window.gtag("event", "macro_" + kind, { macro_item: item });
      else if (Array.isArray(window.dataLayer)) window.dataLayer.push({ event: "macro_" + kind, macro_item: item });
    } catch (err) { /* counting must never disturb the page */ }
  }
  window.addEventListener("message", function (e) {
    if (e.source === f.contentWindow && e.data && typeof e.data.snowgumEvent === "string") count(e.data.snowgumEvent, e.data.item);
    if (e.source === f.contentWindow && e.data && typeof e.data.snowgumHeight === "number") f.style.height = (e.data.snowgumHeight + 24) + "px";
  });
})();
