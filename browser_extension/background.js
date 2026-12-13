const HOST_NAME = "com.omnivault.bridge";
const pendingMeta = new Map();

function sendNative(payload) {
  return new Promise((resolve) => {
    try {
      chrome.runtime.sendNativeMessage(HOST_NAME, payload, (reply) => {
        if (chrome.runtime.lastError) {
          resolve({ ok: false, error: chrome.runtime.lastError.message });
          return;
        }
        resolve(reply || { ok: false });
      });
    } catch (err) {
      resolve({ ok: false, error: String(err) });
    }
  });
}

async function getActiveTabTitle() {
  try {
    const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
    return tabs && tabs[0] ? (tabs[0].title || "") : "";
  } catch {
    return "";
  }
}

async function handlePreflight(item) {
  const tabTitle = await getActiveTabTitle();
  pendingMeta.set(item.id, {
    url: item.finalUrl || item.url || "",
    referrer: item.referrer || "",
    tabTitle,
    mime: item.mime || "",
    fileSize: item.fileSize || 0,
  });

  const reply = await sendNative({
    action: "preflight_check",
    url: item.url || "",
    finalUrl: item.finalUrl || item.url || "",
    filename: item.filename || "",
    fileSize: item.fileSize || 0,
    referrer: item.referrer || "",
    tabTitle,
  });

  if (reply && reply.action === "cancel") {
    try {
      await chrome.downloads.cancel(item.id);
      pendingMeta.delete(item.id);
      console.info("OmniVault canceled duplicate download:", item.filename, reply.existing_path);
    } catch (err) {
      console.warn("OmniVault cancel failed:", err);
    }
  }
}

if (chrome.downloads && chrome.downloads.onDeterminingFilename) {
  chrome.downloads.onDeterminingFilename.addListener((item, suggest) => {
    handlePreflight(item).finally(() => {
      try { suggest(); } catch {}
    });
    return true;
  });
} else if (chrome.downloads && chrome.downloads.onCreated) {
  chrome.downloads.onCreated.addListener((item) => {
    handlePreflight(item);
  });
}

if (chrome.downloads && chrome.downloads.onChanged) {
  chrome.downloads.onChanged.addListener(async (delta) => {
    if (!delta.state || delta.state.current !== "complete") return;
    const [item] = await chrome.downloads.search({ id: delta.id });
    if (!item || !item.filename) return;
    const meta = pendingMeta.get(delta.id) || {};
    pendingMeta.delete(delta.id);

    await sendNative({
      action: "record_download",
      path: item.filename,
      url: item.finalUrl || item.url || meta.url || "",
      referrer: item.referrer || meta.referrer || "",
      tabTitle: meta.tabTitle || "",
      mime: item.mime || meta.mime || "",
      fileSize: item.fileSize || meta.fileSize || 0,
      sourceApp: "browser_extension",
    });
  });
}

