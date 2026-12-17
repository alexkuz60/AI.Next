/*
 * Startup overlay for the matrix workspace.
 *
 * The first paint waits for plotly.js and for the first Dash render, so the
 * graph area stays blank for seconds.  The overlay covers it and names the
 * stage that is running; it disappears as soon as the plot has an SVG.
 */
(function () {
  "use strict";

  var OVERLAY_ID = "id-boot-overlay";
  var STAGE_ID = "id-boot-stage";
  var GRAPH_ID = "id-matrix";
  var DEADLINE_MS = 30000;

  function drawn() {
    var graph = document.getElementById(GRAPH_ID);
    return !!(graph && graph.querySelector(".main-svg"));
  }

  function setStage(text) {
    var stage = document.getElementById(STAGE_ID);
    if (stage && stage.textContent !== text) {
      stage.textContent = text;
    }
  }

  function hide() {
    var overlay = document.getElementById(OVERLAY_ID);
    if (!overlay || overlay.__bootDone) {
      return;
    }
    overlay.__bootDone = true;
    overlay.classList.add("boot-hidden");
  }

  var started = Date.now();
  var timer = window.setInterval(function () {
    if (drawn()) {
      window.clearInterval(timer);
      hide();
      return;
    }
    setStage(window.Plotly ? "отрисовка матрицы" : "загрузка библиотек графика");
    if (Date.now() - started > DEADLINE_MS) {
      window.clearInterval(timer);
      hide();
    }
  }, 100);

  document.addEventListener("DOMContentLoaded", function () {
    if (drawn()) {
      hide();
    }
  });
})();
