/* Shared WCAG 2.2 accessibility hooks & bidirectional theme/contrast bridge
 * for MkDocs Material /reference/ subsites across Skyborn portals.
 */
(function () {
  "use strict";

  function detectPortalPrefix() {
    var meta = document.querySelector('meta[name="skyborn-portal-prefix"]');
    if (meta && meta.getAttribute("content")) {
      return meta.getAttribute("content").trim();
    }
    var title = (document.title || "").toLowerCase();
    if (title.indexOf("netcdf-rust") !== -1) {
      return "netcdf-rust";
    }
    if (title.indexOf("regionmaskx") !== -1) {
      return "regionmaskx";
    }
    return "gribx";
  }

  var PORTAL_PREFIX = detectPortalPrefix();
  var THEME_KEY = PORTAL_PREFIX + "-theme";
  var ATLAS_THEME_KEY = PORTAL_PREFIX + "-atlas-theme";
  var CONTRAST_KEY = PORTAL_PREFIX + "-contrast";

  function safeGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (e) {
      return null;
    }
  }

  function safeSet(key, val) {
    try {
      window.localStorage.setItem(key, val);
    } catch (e) {}
  }

  function readPortalTheme() {
    var saved = safeGet(THEME_KEY) || safeGet(ATLAS_THEME_KEY);
    if (saved === "dark" || saved === "light") {
      return saved;
    }
    if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      return "dark";
    }
    return "light";
  }

  function writePortalTheme(theme) {
    if (theme !== "dark" && theme !== "light") {
      return;
    }
    safeSet(THEME_KEY, theme);
    safeSet(ATLAS_THEME_KEY, theme);
    document.documentElement.setAttribute("data-theme", theme);
  }

  function getPaletteStorageKey() {
    if (typeof window.__md_scope !== "undefined" && window.__md_scope && window.__md_scope.pathname) {
      return window.__md_scope.pathname + ".__palette";
    }
    return null;
  }

  function applyThemeToMaterial(theme) {
    var isDark = theme === "dark";
    var scheme = isDark ? "slate" : "default";
    document.documentElement.setAttribute("data-theme", theme);
    if (document.body) {
      document.body.setAttribute("data-md-color-scheme", scheme);
      document.body.setAttribute("data-md-color-primary", "custom");
      document.body.setAttribute("data-md-color-accent", "custom");
    }
    var inputs = document.querySelectorAll('input[name="__palette"]');
    for (var i = 0; i < inputs.length; i += 1) {
      var input = inputs[i];
      var match = input.getAttribute("data-md-color-scheme") === scheme;
      if (input.checked !== match) {
        input.checked = match;
      }
      var nextLabel = input.nextElementSibling;
      if (nextLabel && nextLabel.tagName === "LABEL") {
        nextLabel.hidden = !match;
      }
    }
    var paletteKey = getPaletteStorageKey();
    if (paletteKey) {
      safeSet(
        paletteKey,
        JSON.stringify({
          index: isDark ? 1 : 0,
          color: {
            media: isDark ? "(prefers-color-scheme: dark)" : "(prefers-color-scheme: light)",
            scheme: scheme,
            primary: "custom",
            accent: "custom"
          }
        })
      );
    }
  }

  function readPortalContrast() {
    var saved = safeGet(CONTRAST_KEY);
    if (saved === "high" || saved === "standard") {
      return saved;
    }
    if (window.matchMedia && window.matchMedia("(prefers-contrast: more)").matches) {
      return "high";
    }
    return "standard";
  }

  function applyContrast(mode, persist) {
    var normalized = mode === "high" ? "high" : "standard";
    document.documentElement.setAttribute("data-contrast", normalized);
    if (persist) {
      safeSet(CONTRAST_KEY, normalized);
    }
    var btn = document.getElementById("skyborn-ref-contrast-toggle");
    if (btn) {
      btn.setAttribute("aria-pressed", normalized === "high" ? "true" : "false");
    }
  }

  function ensureContrastToggle() {
    var headerInner = document.querySelector(".md-header__inner");
    if (!headerInner) {
      return;
    }
    var existing = document.getElementById("skyborn-ref-contrast-toggle");
    if (!existing) {
      var btn = document.createElement("button");
      btn.type = "button";
      btn.id = "skyborn-ref-contrast-toggle";
      btn.className = "md-header__button md-header__button--contrast";
      btn.setAttribute("aria-label", "Toggle high contrast mode");
      btn.setAttribute("title", "Toggle high contrast mode");
      btn.setAttribute("aria-pressed", readPortalContrast() === "high" ? "true" : "false");
      btn.innerHTML =
        '<svg viewBox="0 0 16 16" width="18" height="18" aria-hidden="true" focusable="false">' +
        '<rect x="2" y="2" width="12" height="12" rx="1.5" fill="none" stroke="currentColor" stroke-width="1.5"/>' +
        '<path d="M2.5 13.5 L13.5 2.5 L13.5 13.5 Z" fill="currentColor"/></svg>';
      btn.addEventListener("click", function () {
        var next = document.documentElement.getAttribute("data-contrast") === "high" ? "standard" : "high";
        applyContrast(next, true);
      });
      var paletteForm = headerInner.querySelector('form[data-md-component="palette"]');
      if (paletteForm && paletteForm.parentNode === headerInner) {
        headerInner.insertBefore(btn, paletteForm.nextSibling);
      } else {
        var searchLabel = headerInner.querySelector('label[for="__search"]');
        if (searchLabel && searchLabel.parentNode === headerInner) {
          headerInner.insertBefore(btn, searchLabel);
        } else {
          headerInner.appendChild(btn);
        }
      }
    } else {
      existing.setAttribute("aria-pressed", readPortalContrast() === "high" ? "true" : "false");
    }
  }

  function bindThemeSync() {
    var saved = safeGet(THEME_KEY) || safeGet(ATLAS_THEME_KEY);
    if (saved === "dark" || saved === "light") {
      applyThemeToMaterial(saved);
    } else if (document.body) {
      var scheme = document.body.getAttribute("data-md-color-scheme");
      document.documentElement.setAttribute("data-theme", scheme === "slate" ? "dark" : "light");
    }

    var inputs = document.querySelectorAll('input[name="__palette"]');
    for (var i = 0; i < inputs.length; i += 1) {
      var input = inputs[i];
      if (input.dataset.skybornThemeBound === "true") {
        continue;
      }
      input.dataset.skybornThemeBound = "true";
      input.addEventListener("change", function () {
        if (!this.checked) {
          return;
        }
        var nextScheme = this.getAttribute("data-md-color-scheme");
        var nextTheme = nextScheme === "slate" ? "dark" : "light";
        writePortalTheme(nextTheme);
      });
    }

    if (document.body && !document.body.dataset.skybornThemeObserver && typeof MutationObserver !== "undefined") {
      document.body.dataset.skybornThemeObserver = "true";
      var observer = new MutationObserver(function (mutations) {
        for (var j = 0; j < mutations.length; j += 1) {
          if (mutations[j].attributeName === "data-md-color-scheme") {
            var currentScheme = document.body.getAttribute("data-md-color-scheme");
            var currentTheme = currentScheme === "slate" ? "dark" : "light";
            writePortalTheme(currentTheme);
          }
        }
      });
      observer.observe(document.body, { attributes: true, attributeFilter: ["data-md-color-scheme"] });
    }

    if (!window.__skybornStorageSyncBound) {
      window.__skybornStorageSyncBound = true;
      window.addEventListener("storage", function (ev) {
        if (!ev || !ev.key) {
          return;
        }
        if (ev.key === THEME_KEY || ev.key === ATLAS_THEME_KEY) {
          applyThemeToMaterial(readPortalTheme());
        } else if (ev.key === CONTRAST_KEY) {
          applyContrast(readPortalContrast(), false);
        }
      });
    }
  }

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
    applyContrast(readPortalContrast(), false);
    ensureContrastToggle();
    bindThemeSync();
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
