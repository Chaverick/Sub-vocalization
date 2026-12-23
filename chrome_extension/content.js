// Content script: inserts transcribed text into focused ChatGPT/Claude/Gemini/Gmail/Slack inputs.

if (!window.__subvocContentBound) {
  window.__subvocContentBound = true;

  function insertIntoEditable(text) {
    let el = document.activeElement;

    // If focus was inside the Side Panel, fall back to the primary visible prompt box on the page
    if (!el || el === document.body || el === document.documentElement) {
      el = document.querySelector(
        'textarea:not([disabled]), [contenteditable="true"][role="textbox"], div[contenteditable="true"], input[type="text"]:not([disabled])'
      );
      if (el) el.focus();
    }
    if (!el) return { ok: false, error: "Click inside a chat box first." };

    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      const start = el.selectionStart ?? el.value.length;
      const end = el.selectionEnd ?? el.value.length;
      const nextValue = el.value.slice(0, start) + text + el.value.slice(end);
      const proto = Object.getPrototypeOf(el);
      const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
      if (setter) {
        setter.call(el, nextValue);
      } else {
        el.value = nextValue;
      }
      el.selectionStart = el.selectionEnd = start + text.length;
      el.dispatchEvent(new Event("input", { bubbles: true }));
      el.dispatchEvent(new Event("change", { bubbles: true }));
      return { ok: true };
    }

    if (el.isContentEditable) {
      el.focus();
      const inserted = document.execCommand("insertText", false, text);
      if (!inserted) {
        el.textContent = (el.textContent || "") + text;
        el.dispatchEvent(new InputEvent("input", { bubbles: true, data: text }));
      }
      return { ok: true };
    }

    return { ok: false, error: "Focused element is not editable." };
  }

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg?.type === "INSERT_TEXT") {
      sendResponse(insertIntoEditable(msg.text || ""));
    }
  });
}
