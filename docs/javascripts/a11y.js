/* Shared WCAG 2.2 accessibility hooks for MkDocs Material reference docs. */
(function () {
  "use strict";

  function enhanceScrollableTables() {
    var wrappers = document.querySelectorAll(".md-typeset__scrollwrap");
    for (var i = 0; i < wrappers.length; i += 1) {
      var wrapper = wrappers[i];
      if (!wrapper.querySelector("table")) {
        continue;
      }
      if (!wrapper.hasAttribute("tabindex")) {
        wrapper.setAttribute("tabindex", "0");
      }
      if (!wrapper.hasAttribute("role")) {
        wrapper.setAttribute("role", "region");
      }
      if (!wrapper.hasAttribute("aria-label")) {
        wrapper.setAttribute("aria-label", "Scrollable data table");
      }
    }
  }

  function syncSearchScrollwrap(toggle, scrollwrap) {
    if (toggle.checked) {
      scrollwrap.removeAttribute("inert");
      scrollwrap.inert = false;
      scrollwrap.setAttribute("tabindex", "0");
    } else {
      scrollwrap.setAttribute("inert", "");
      scrollwrap.inert = true;
      scrollwrap.setAttribute("tabindex", "-1");
    }
  }

  function bindSearchToggle() {
    var toggle = document.getElementById("__search");
    var scrollwrap = document.querySelector(".md-search__scrollwrap");
    if (!toggle || !scrollwrap) {
      return;
    }

    syncSearchScrollwrap(toggle, scrollwrap);

    if (toggle.dataset.a11ySearchBound !== "true") {
      toggle.dataset.a11ySearchBound = "true";
      toggle.addEventListener("change", function () {
        var currentScrollwrap = document.querySelector(".md-search__scrollwrap");
        if (currentScrollwrap) {
          syncSearchScrollwrap(toggle, currentScrollwrap);
        }
      });
    }
  }

  function initA11y() {
    enhanceScrollableTables();
    bindSearchToggle();
    if (typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(enhanceScrollableTables);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initA11y);
  } else {
    initA11y();
  }

  if (typeof document$ !== "undefined" && typeof document$.subscribe === "function") {
    document$.subscribe(initA11y);
  }
})();
