/*
 * Vertical cursor line across the waves and matrix rows.
 *
 * Plotly shares hover only inside one subplot, and matched axes are separate
 * axis objects, so hoversubplots cannot span the two rows.  A one-pixel overlay
 * positioned from the hovered x value gives the cursor sync without a server
 * round-trip or a Plotly relayout.
 */
(function () {
  "use strict";

  var GRAPH_IDS = ["id-matrix", "id-blind-matrix"];
  var tries = 0;

  function findGraph(id) {
    var root = document.getElementById(id);
    if (!root) {
      return null;
    }
    return root.classList.contains("js-plotly-plot")
      ? root
      : root.querySelector(".js-plotly-plot");
  }

  function attach(graph) {
    if (!graph || graph.__cursorSyncLine) {
      return;
    }
    var line = document.createElement("div");
    line.className = "cursor-sync-line";
    graph.appendChild(line);
    graph.__cursorSyncLine = line;

    graph.on("plotly_hover", function (event) {
      var point = event && event.points && event.points[0];
      if (!point || point.x === undefined || point.x === null) {
        return;
      }
      var axis = graph._fullLayout.xaxis2;
      var pixel = axis._offset + axis.l2p(axis.d2l(point.x));
      line.style.left = pixel + "px";
      line.style.display = "block";
    });
    graph.on("plotly_unhover", function () {
      line.style.display = "none";
    });
    graph.on("plotly_relayout", function () {
      line.style.display = "none";
    });
  }

  function scan() {
    var pending = 0;
    GRAPH_IDS.forEach(function (id) {
      var graph = findGraph(id);
      if (!graph || typeof graph.on !== "function") {
        pending += 1;
        return;
      }
      attach(graph);
    });
    return pending;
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

  var timer = window.setInterval(function () {
    var pending = scan();
    if (pending === 0 || ++tries > 60) {
      window.clearInterval(timer);
    }
  }, 250);
})();
