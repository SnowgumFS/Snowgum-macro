/* Snowgum macro dashboard: embed loader for a Squarespace Code Block (or any web page).
   Usage on the page:
     <div id="snowgum-macro"></div>
     <script src="https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/web/embed.js"></script>
   It loads the dashboard page from the same repository into an isolated iframe (so the site's styles and the dashboard's
   styles cannot clash) and sizes the iframe to its content. The dashboard itself fetches docs/data/dashboard.json, which the
   daily GitHub Action refreshes. Nothing is stored in Squarespace except these two lines. */
(function () {
  var host = document.getElementById("snowgum-macro");
  if (!host) { host = document.createElement("div"); document.currentScript.parentNode.insertBefore(host, document.currentScript); }
  var base = (host.getAttribute("data-src") || "https://cdn.jsdelivr.net/gh/SnowgumFS/Snowgum-macro@main/docs/dashboard.html");
  var f = document.createElement("iframe");
  f.title = "Snowgum macro dashboard";
  f.style.cssText = "width:100%;border:0;display:block;min-height:900px";
  f.setAttribute("loading", "lazy");
  host.appendChild(f);
  fetch(base, { cache: "no-store" }).then(function (r) {
    if (!r.ok) throw new Error("HTTP " + r.status);
    return r.text();
  }).then(function (html) { f.srcdoc = html; })
    .catch(function (e) { host.innerHTML = "<p style='font:14px sans-serif'>The macro dashboard could not be loaded (" + String(e.message || e) + "). Please refresh later.</p>"; });
  window.addEventListener("message", function (e) {
    if (e.source === f.contentWindow && e.data && typeof e.data.snowgumHeight === "number") f.style.height = (e.data.snowgumHeight + 24) + "px";
  });
})();
