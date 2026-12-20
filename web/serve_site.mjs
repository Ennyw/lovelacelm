// Local stand-in for Vercel: serves ../site and runs site/api/*.js with Vercel-style req/res helpers.
import http from "node:http"; import fs from "node:fs"; import path from "node:path"; import { pathToFileURL } from "node:url";
const ROOT = path.resolve("../site"), TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".wasm": "application/wasm", ".mp4": "video/mp4", ".jpg": "image/jpeg" };
http.createServer(async (req, res) => {
  const u = new URL(req.url, "http://x");
  res.status = (c) => { res.statusCode = c; return res; }; res.json = (o) => { res.setHeader("content-type", "application/json"); res.end(JSON.stringify(o)); }; res.send = (b) => res.end(b);
  let m;
  if ((m = u.pathname.match(/^\/api\/koios\/([a-z_]+)$/)) || u.pathname === "/api/status") {
    req.query = Object.fromEntries(u.searchParams); if (m) req.query.path = m[1];
    const mod = await import(pathToFileURL(path.join(ROOT, "api", m ? "koios.js" : "status.js")).href); return mod.default(req, res);
  }
  const f = path.join(ROOT, u.pathname === "/" ? "index.html" : decodeURIComponent(u.pathname));
  if (!f.startsWith(ROOT) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { res.statusCode = 404; return res.end("not found"); }
  res.setHeader("content-type", TYPES[path.extname(f)] || "application/octet-stream"); fs.createReadStream(f).pipe(res);
}).listen(48213, "127.0.0.1", () => console.log("serving site on 48213"));
