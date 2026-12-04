/*
 * Ctrl+click bridge for the matrix figure.
 *
 * Dash `clickData` carries no modifier keys, so the raw Plotly click event is
 * forwarded to a dcc.Store together with the Ctrl/Meta flag.  The server
 * callback then decides between "select depth" and "toggle cell mark".
 */
(function () {
  "use strict";

  var GRAPH_ID = "id-matrix";
  var STORE_ID = "id-matrix-click-store";
  var seq = 0;

  function send(points, ctrl) {
    if (!window.dash_clientside || !window.dash_clientside.set_props) {
      return;
    }
    seq += 1;
    window.dash_clientside.set_props(STORE_ID, {
      data: { points: points, ctrl: ctrl, seq: seq },
    });
  }

  function bind(gd) {
    if (!gd || gd.dataset.cellSelectBound === "1") {
      return;
    }
    if (typeof gd.on !== "function") {
      return;
    }
    gd.dataset.cellSelectBound = "1";
    gd.on("plotly_click", function (event) {
      var pts = (event && event.points) || [];
      if (!pts.length) {
        return;
      }
      var src = event.event || {};
      send(
        pts.map(function (p) {
          return { curveNumber: p.curveNumber, x: p.x, y: p.y };
        }),
        Boolean(src.ctrlKey || src.metaKey)
      );
    });
  }

  function scan() {
    var root = document.getElementById(GRAPH_ID);
    if (!root) {
      return;
    }
    var gd = root.classList.contains("js-plotly-plot")
      ? root
      : root.querySelector(".js-plotly-plot");
    bind(gd);
  }

  var scheduled = false;
  function schedule() {
    if (scheduled) {
      return;
    }
    scheduled = true;
    window.requestAnimationFrame(function () {
      scheduled = false;
      scan();
    });
  }

  document.addEventListener("DOMContentLoaded", schedule);
  new MutationObserver(schedule).observe(document.documentElement, {
    childList: true,
    subtree: true,
  });
  schedule();
})();
