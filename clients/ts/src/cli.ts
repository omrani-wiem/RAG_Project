#!/usr/bin/env node
import { HybridRagClient } from "./index.js";

const [query, groups = "all"] = process.argv.slice(2);
if (!query) {
  console.error('usage : rag-search "<requête>" [groupe1,groupe2]');
  process.exit(1);
}

const client = new HybridRagClient(process.env.RAG_API_URL ?? "http://localhost:8000");
const res = await client.search(query, groups.split(","));

console.log(`profil=${res.profile}  tokens=${res.context_tokens}  total=${res.timings_ms.total?.toFixed(1)} ms`);
res.hits.forEach((h, i) => {
  const channels = Object.entries(h.channels).map(([c, r]) => `${c}#${r}`).join(" ");
  console.log(`${String(i + 1).padStart(2)}. [${h.source_type}/${h.lang}] ${h.title}  (${channels})`);
});
