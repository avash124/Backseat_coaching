// Shared by the review pages: requests to the local server, and key names. A classic script.
"use strict";

/** JSON from /api/<path>. Rejects with the server's message; `status` is 0 without an answer. */
async function request(path, options) {
  let response;
  try {
    response = await fetch(`/api/${path}`, options);
  } catch {
    const error = new Error("The server doesn't answer. Is the command still running?");
    throw Object.assign(error, { status: 0 });
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error ?? `Error ${response.status}`);
    throw Object.assign(error, { status: response.status });
  }
  return data;
}

const apiGet = (path, query = {}) => request(`${path}?${new URLSearchParams(query)}`);

const apiPost = (path, body) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", "X-Review": "1" },
    body: JSON.stringify(body),
  });

/**
 * The key's name: "a".."z", "0".."9", or the browser's name ("Enter", "ArrowLeft").
 * Letters go by what is printed on the key. A layout without Latin letters, and digits that
 * need Shift (French), go by the key's place.
 */
function keyName(event) {
  if (/^[a-z0-9]$/i.test(event.key)) return event.key.toLowerCase();
  const place = /^(?:Key([A-Z])|Digit(\d))$/.exec(event.code);
  if (place) return (place[1] ?? place[2]).toLowerCase();
  return event.key;
}

/** True while the person types into a field: page keys must not fire then. */
const isTyping = (event) =>
  event.isComposing || event.target.closest?.("input, textarea, select, [contenteditable]") != null;
