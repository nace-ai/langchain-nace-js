/**
 * RAG cookbook: rerank retrieved passages with Drex, and drop the ones that don't help.
 *
 * A first-stage retriever (a vector store, BM25, ...) returns candidates in
 * rough order. `NaceRerank` asks Drex, for each one, whether it helps answer the
 * question, sorts by that probability and keeps the ones above `minProbability`.
 * Here the candidates are a fixed list, so the run is reproducible.
 *
 * Each passage gets its own probability of helping answer the query, so a threshold
 * can keep five passages, one, or none. The other passages in the request and their
 * order can shift a score slightly, so choose the threshold on representative queries
 * and pin the model (for example `drex-max-v2`) if you rely on it.
 *
 *     export NACE_API_KEY=nace_sk_...
 *     npx tsx examples/rerank.ts
 *
 * All passages are synthetic.
 */
import { Document } from "@langchain/core/documents";
import { NaceRerank } from "@nace-ai/langchain-nace";

const CANDIDATES = [
  "Invoices are emailed on the first business day of each month.",
  "To rotate an API key, open Settings > API keys and click Rotate next to the key.",
  "Our support team answers within one business day.",
  "A rotated key keeps working for 24 hours, so update your services before then.",
  "API keys are shown once, when you create them; store them in a secrets manager.",
  "The status page lists current incidents and planned maintenance.",
].map((pageContent, i) => new Document({ pageContent, metadata: { source: `kb-${i}` } }));

const QUERY = "How do I rotate an API key without downtime?";

const reranker = new NaceRerank({ topN: 3, minProbability: 0.5 });
const ranked = await reranker.compressDocuments(CANDIDATES, QUERY);

console.log(`Query: ${QUERY}\n`);
for (const doc of ranked) {
  const score = (doc.metadata.relevanceScore as number).toFixed(3);
  console.log(`${score}  [${doc.metadata.source}] ${doc.pageContent}`);
}

const sources = ranked.map((doc) => doc.metadata.source);
if (!sources.includes("kb-1") || !sources.includes("kb-3")) {
  throw new Error(`Expected kb-1 and kb-3 among the kept passages, got ${sources.join(", ")}`);
}
if (sources.some((source) => ["kb-0", "kb-2", "kb-5"].includes(source))) {
  throw new Error(`An off-topic passage passed the threshold: ${sources.join(", ")}`);
}
