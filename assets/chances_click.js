/*
 * Click bridge for the chances figure.
 *
 * Dash `clickData` carries neither modifier keys nor the cursor position, so the
 * raw click is translated here: the pixel is converted through the Plotly axes
 * into a percentage (the gate) and a track number.  The server callback then
 * decides between "toggle the gate" and "toggle one track".
 */
(function () {
  "use strict";

  var GRAPH_ID = "id-chances";
  var STORE_ID = "id-chances-click-store";
  var seq = 0;

  function send(payload) {
    if (!window.dash_clientside || !window.dash_clientside.set_props) {
      return;
    }
    seq += 1;
    payload.seq = seq;
    window.dash_clientside.set_props(STORE_ID, { data: payload });
  }

  function bind(gd) {
    if (!gd || gd.dataset.chancesClickBound === "1") {
      return;
    }
    gd.dataset.chancesClickBound = "1";
    gd.addEventListener("click", function (ev) {
      if (ev.button !== 0) {
        return;
      }
      var drag = gd.querySelector(".nsewdrag");
      var layout = gd._fullLayout;
      if (!drag || !layout || !layout.xaxis || !layout.yaxis) {
        return;
      }
      var box = drag.getBoundingClientRect();
      if (
        ev.clientX < box.left ||
        ev.clientX > box.right ||
        ev.clientY < box.top ||
        ev.clientY > box.bottom
      ) {
        return;
      }
      var x = layout.xaxis.p2d(ev.clientX - box.left);
      var y = layout.yaxis.p2d(ev.clientY - box.top);
      if (!isFinite(x) || !isFinite(y)) {
        return;
      }
      send({
        x: x,
        track: Math.round(y),
        ctrl: Boolean(ev.ctrlKey || ev.metaKey),
      });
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
