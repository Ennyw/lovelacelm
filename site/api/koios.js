// Relays the handful of Koios (Cardano Preprod) calls the page needs. Browsers can't call Koios directly
// (no CORS on its responses). Only these endpoints pass, nothing is stored, and no keys are involved.
const KOIOS = "https://preprod.koios.rest/api/v1";
const ALLOWED = new Set(["tip", "epoch_params", "address_utxos", "address_info", "asset_utxos", "credential_utxos", "utxo_info", "tx_status", "submittx", "datum_info", "script_info"]);

export const config = { api: { bodyParser: false } };

export default async function handler(req, res) {
  const path = String(req.query.path || "");
  if (!ALLOWED.has(path)) return res.status(404).json({ error: "not relayed" });
  if (!["GET", "POST"].includes(req.method)) return res.status(405).end();
  const chunks = []; for await (const c of req) chunks.push(c);
  const qs = new URLSearchParams(req.query); qs.delete("path");
  try {
    const r = await fetch(`${KOIOS}/${path}${qs.size ? "?" + qs : ""}`, {
      method: req.method,
      headers: { "content-type": req.headers["content-type"] || "application/json", accept: req.headers.accept || "application/json" },
      body: req.method === "POST" ? Buffer.concat(chunks) : undefined,
    });
    res.status(r.status).setHeader("content-type", r.headers.get("content-type") || "application/json");
    return res.send(Buffer.from(await r.arrayBuffer()));
  } catch {
    return res.status(502).json({ error: "chain API unreachable" });
  }
}
