(() => {
  if (location.origin + "/" !== "__ORIGIN__" || location.pathname !== "/") return;
  const menu = document.createElement("select");
  menu.className = "rc-select";
  menu.setAttribute("aria-label", "Open Audivane app");
  menu.title = "Open Audivane app";
  menu.style.cssText = "width: 5.5rem; margin: 0; flex: none; order: 3";
  menu.add(new Option("Apps", "", true, true));
  for (const name of "__APPS__".split("|")) menu.add(new Option(name));
  menu.addEventListener("change", event => {
    const name = menu.value;
    menu.selectedIndex = 0;
    if (event.isTrusted && name) window.webkit.messageHandlers.companion.postMessage(name);
  });

  // Roomcal mounts its header only after a session opens. Keep the selector
  // out of its narrow header so the Stop control is always visible.
  function mount() {
    const header = document.querySelector("header.top, .rc-wide .rc-header, .rc-medium .rc-header, .rc-narrow .rc-menu");
    if (header && menu.parentNode !== header) header.append(menu);
    else if (!header && menu.isConnected) menu.remove();
  }
  mount();
  const root = document.getElementById("root");
  if (root) new MutationObserver(mount).observe(root, { childList: true, subtree: true, attributes: true, attributeFilter: ["data-layout"] });
})();
