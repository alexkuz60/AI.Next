/*
 * Ctrl+click bridge for the matrix figures.
 *
 * Dash `clickData` carries no modifier keys, so the raw Plotly click event is
 * forwarded to a dcc.Store together with the Ctrl/Meta flag.  The server
 * callback then decides between "select depth" and "toggle cell mark".
 */
(function () {
  "use strict";

  var PAIRS = [
    { graph: "id-matrix", store: "id-matrix-click-store" },
    { graph: "id-blind-matrix", store: "id-blind-click-store", exact: true },
  ];
  var SNAP_PIXELS = 8;
  var seq = {};

  function send(storeId, points, ctrl) {
    if (!window.dash_clientside || !window.dash_clientside.set_props) {
      return;
    }
    seq[storeId] = (seq[storeId] || 0) + 1;
    window.dash_clientside.set_props(storeId, {
      data: { points: points, ctrl: ctrl, seq: seq[storeId] },
    });
  }

  /*
   * Unified hover reports the nearest node of the drawn track, which can be
   * several columns away, so the cell is taken from the pointer position.  An
   * empty cell under Ctrl+click yields to the closest filled one nearby.
   */
  function cellPoint(gd, src, ctrl) {
    var layout = gd._fullLayout;
    var ax = layout.xaxis2;
    var ay = layout.yaxis2;
    var index = gd._fullData.findIndex(function (t) {
      return t.uid === "matrix-h";
    });
    if (index < 0) {
      return null;
    }
    var box = gd.getBoundingClientRect();
    var px = src.clientX - box.left - ax._offset;
    var py = src.clientY - box.top - ay._offset;
    if (px < 0 || px > ax._length || py < 0 || py > ay._length) {
      return null;
    }
    var z = gd._fullData[index].z;
    var x = Math.round(ax.p2l(px));
    var y = Math.round(ay.p2l(py));
    var best = { curveNumber: index, x: x, y: y };
    if (!ctrl || (z[y] && z[y][x] > 0)) {
      return best;
    }
    var limit = SNAP_PIXELS;
    for (var row = 0; row < z.length; row += 1) {
      var dy = ay.l2p(row) - py;
      if (Math.abs(dy) > SNAP_PIXELS) {
        continue;
      }
      for (var col = 0; col < z[row].length; col += 1) {
        var distance = Math.hypot(ax.l2p(col) - px, dy);
        if (z[row][col] > 0 && distance <= limit) {
          limit = distance;
          best = { curveNumber: index, x: col, y: row };
        }
      }
    }
    return best;
  }

  function bind(gd, pair) {
    var storeId = pair.store;
    if (!gd || typeof gd.on !== "function") {
      return;
    }
    if (!gd.__cellSelectBound) {
      gd.__cellSelectBound = {};
    }
    if (gd.__cellSelectBound[storeId]) {
      return;
    }
    gd.__cellSelectBound[storeId] = true;
    gd.on("plotly_click", function (event) {
      var pts = (event && event.points) || [];
      if (!pts.length) {
        return;
      }
      var src = event.event || {};
      var ctrl = Boolean(src.ctrlKey || src.metaKey);
      var cell = pair.exact ? cellPoint(gd, src, ctrl) : null;
      if (cell) {
        send(storeId, [cell], ctrl);
        return;
      }
      send(
        storeId,
        pts.map(function (p) {
          return { curveNumber: p.curveNumber, x: p.x, y: p.y };
        }),
        ctrl
      );
    });
  }

  function scan() {
    PAIRS.forEach(function (pair) {
      var root = document.getElementById(pair.graph);
      if (!root) {
        return;
      }
      var gd = root.classList.contains("js-plotly-plot")
        ? root
        : root.querySelector(".js-plotly-plot");
      bind(gd, pair);
    });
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
