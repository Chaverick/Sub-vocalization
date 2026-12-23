// Background service worker: opens Side Panel and relays hotkey commands & chat insertion.

chrome.sidePanel
  .setPanelBehavior({ openPanelOnActionClick: true })
  .catch((err) => console.error("[subvoc] setPanelBehavior error:", err));

chrome.commands.onCommand.addListener((command) => {
  chrome.runtime.sendMessage({ type: "HOTKEY_COMMAND", command }).catch(() => {
    // Side panel might not be open yet
  });
});

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "INSERT_TEXT_ACTIVE_TAB" && typeof msg.text === "string") {
    chrome.tabs.query({ active: true, currentWindow: true }, async (tabs) => {
      const tab = tabs?.[0];
      if (!tab?.id) {
        sendResponse({ ok: false, error: "No active browser tab found." });
        return;
      }
      try {
        await chrome.scripting.executeScript({
          target: { tabId: tab.id },
          files: ["content.js"],
        });
        chrome.tabs.sendMessage(
          tab.id,
          { type: "INSERT_TEXT", text: msg.text },
          (resp) => {
            if (chrome.runtime.lastError) {
              sendResponse({ ok: false, error: chrome.runtime.lastError.message });
            } else {
              sendResponse(resp || { ok: true });
            }
          }
        );
      } catch (err) {
        sendResponse({ ok: false, error: String(err) });
      }
    });
    return true; // keep channel open for async response
  }
  return false;
});
