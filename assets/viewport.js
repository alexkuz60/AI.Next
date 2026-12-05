/*
 * Viewport height bridge.
 *
 * The matrix figure fills the window height, so the vertical balance slider
 * must follow the same size.  The window height is pushed into a dcc.Store and
 * a clientside callback turns it into the slider's pixel height.
 */
(function () {
  "use strict";

  var STORE_ID = "id-viewport";
  var last = 0;

  function push() {
    var height = window.innerHeight || 900;
    if (height === last) {
      return;
    }
    last = height;
    if (!window.dash_clientside || !window.dash_clientside.set_props) {
      return;
    }
    window.dash_clientside.set_props(STORE_ID, { data: { h: height } });
  }

  var scheduled = false;
  function schedule() {
    if (scheduled) {
      return;
    }
    scheduled = true;
    window.requestAnimationFrame(function () {
      scheduled = false;
      push();
    });
  }

  window.addEventListener("resize", schedule);
  document.addEventListener("DOMContentLoaded", schedule);
  schedule();
})();
