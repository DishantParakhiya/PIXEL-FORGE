// Thin wrapper over the JSON API. Errors carry the server's {code, message}.

export class ApiError extends Error {
  constructor(status, body) {
    super(body?.message || `Request failed (${status})`);
    this.status = status;
    this.code = body?.code || "error";
  }
}

async function request(path, { method = "GET", json, body, headers = {}, blob = false } = {}) {
  const init = { method, headers: { ...headers } };
  if (json !== undefined) {
    init.body = JSON.stringify(json);
    init.headers["Content-Type"] = "application/json";
  } else if (body !== undefined) {
    init.body = body;
  }
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = null;
    try { detail = await res.json(); } catch { /* not JSON */ }
    throw new ApiError(res.status, detail);
  }
  if (blob) {
    const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") || "")?.[1];
    return { blob: await res.blob(), name };
  }
  return res.json();
}

export const api = {
  catalogue: () => request("/api/catalogue"),
  showcase: () => request("/api/showcase"),
  sample: (key) => request("/api/sample", { method: "POST", json: { key } }),
  upload: (file, name) => request("/api/image", {
    method: "POST", body: file,
    headers: { "Content-Type": "application/octet-stream", "X-Filename": encodeURIComponent(name || "upload.png") },
  }),
  run: (payload) => request("/api/run", { method: "POST", json: payload }),
  exportImage: (payload) => request("/api/export", { method: "POST", json: payload, blob: true }),
  code: (steps, title) => request("/api/code", { method: "POST", json: { steps, title } }),
  share: (steps) => request("/api/share", { method: "POST", json: { steps } }),
  readShare: (token) => request(`/api/share/${encodeURIComponent(token)}`),
  compare: (payload) => request("/api/compare", { method: "POST", json: payload }),
  scratch: (payload) => request("/api/scratch", { method: "POST", json: payload }),
};

export function saveBlob(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}
