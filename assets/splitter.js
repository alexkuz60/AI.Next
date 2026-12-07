/*
 * Row balance splitter.
 *
 * The vertical slider stays in the layout as the fallback control, but it is
 * hidden: dragging the handle or pressing a preset writes the same value into
 * it, so the existing Dash callback patches the row domains unchanged.
 */
(function () {
  "use strict";

  var SLIDER_ID = "id-slider-balance";
  var HANDLE_ID = "id-splitter";
  var GRAPH_ID = "id-matrix";
  var MIN = 0.1;
  var MAX = 1.0;

  var pending = null;
  var frame = 0;
  var lastSent = null;

  function flush() {
    frame = 0;
    if (pending === null) {
      return;
    }
    var value = pending;
    pending = null;
    if (lastSent !== null && Math.abs(value - lastSent) < 0.002) {
      return;
    }
    lastSent = value;
    window.dash_clientside.set_props(SLIDER_ID, { value: value });
  }

  function setBalance(value) {
    var clamped = Math.min(MAX, Math.max(MIN, value));
    if (!window.dash_clientside || !window.dash_clientside.set_props) {
      return;
    }
    pending = clamped;
    if (!frame) {
      frame = window.requestAnimationFrame(flush);
    }
  }

  function graphRect() {
    var root = document.getElementById(GRAPH_ID);
    if (!root) {
      return null;
    }
    var graph = root.classList.contains("js-plotly-plot")
      ? root
      : root.querySelector(".js-plotly-plot");
    return graph ? graph.getBoundingClientRect() : null;
  }

  function balanceFromEvent(event) {
    var rect = graphRect();
    if (!rect || rect.height <= 0) {
      return null;
    }
    return (event.clientY - rect.top) / rect.height;
  }

  function attachHandle() {
    var handle = document.getElementById(HANDLE_ID);
    if (!handle || handle.__balanceBound) {
      return;
    }
    handle.__balanceBound = true;

    handle.addEventListener("mousedown", function (event) {
      event.preventDefault();
      handle.classList.add("splitter-active");

      function onMove(moveEvent) {
        var value = balanceFromEvent(moveEvent);
        if (value !== null) {
          setBalance(value);
        }
      }

      function onUp() {
        handle.classList.remove("splitter-active");
        document.removeEventListener("mousemove", onMove);
        document.removeEventListener("mouseup", onUp);
      }

      document.addEventListener("mousemove", onMove);
      document.addEventListener("mouseup", onUp);
    });
  }

  function attachPresets() {
    [
      ["id-preset-50", 0.5],
      ["id-preset-65", 0.65],
      ["id-preset-35", 0.35],
    ].forEach(function (pair) {
      var button = document.getElementById(pair[0]);
      if (!button || button.__balanceBound) {
        return;
      }
      button.__balanceBound = true;
      button.addEventListener("click", function () {
        setBalance(pair[1]);
      });
    });
  }

  function scan() {
    attachHandle();
    attachPresets();
  }

  document.addEventListener("DOMContentLoaded", scan);
  scan();

  var timer = window.setInterval(function () {
    scan();
    var handle = document.getElementById(HANDLE_ID);
    if (handle && handle.__balanceBound) {
      window.clearInterval(timer);
    }
  }, 250);
})();
