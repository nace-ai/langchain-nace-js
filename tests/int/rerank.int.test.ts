/** Live reranking against Drex (prod by default). Synthetic data only. */
import { Document } from "@langchain/core/documents";
import { describe, expect, it } from "vitest";

import { NaceRerank } from "../../src/index.js";
import { BASE_URL, KEY } from "./live.js";

const PASSAGES = [
  "Our office is closed on public holidays.",
  "To rotate an API key, open Settings, choose API keys, and click Rotate next to the key.",
  "The cafeteria serves lunch from noon to 2 pm.",
  "A rotated key stops working after 24 hours, so update your services before then.",
];

describe.skipIf(!KEY)("NaceRerank live", () => {
  it("puts the passages that answer the question first", async () => {
    const docs = PASSAGES.map((pageContent, i) => new Document({ pageContent, id: `d${i}` }));
    const ranked = await new NaceRerank({ apiKey: KEY, baseUrl: BASE_URL }).compressDocuments(
      docs,
      "How do I rotate an API key?",
    );
    expect(ranked).toHaveLength(4);
    expect(new Set(ranked.slice(0, 2).map((d) => d.id))).toEqual(new Set(["d1", "d3"]));
    const scores = ranked.map((d) => d.metadata.relevanceScore as number);
    expect(scores).toEqual([...scores].sort((a, b) => b - a));
    expect(scores[0]).toBeGreaterThan(0.5);
    expect(scores[3]).toBeLessThan(0.5);
  });

  it("keeps only passages above minProbability, at most topN", async () => {
    const docs = PASSAGES.map((pageContent) => new Document({ pageContent }));
    const ranked = await new NaceRerank({
      apiKey: KEY,
      baseUrl: BASE_URL,
      topN: 1,
      minProbability: 0.5,
    }).compressDocuments(docs, "How do I rotate an API key?");
    expect(ranked).toHaveLength(1);
    expect(ranked[0]!.pageContent).toMatch(/rotate/i);
  });
});
