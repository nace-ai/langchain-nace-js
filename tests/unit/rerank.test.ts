import { Document } from "@langchain/core/documents";
import { describe, expect, it } from "vitest";

import {
  DEFAULT_RERANK_INSTRUCTIONS,
  NaceAPIResponseValidationError,
  NaceError,
  NaceRerank,
  type NaceRerankFields,
  VERSION,
} from "../../src/index.js";
import { fakeDrex, offline, okBody } from "./helpers.js";

/** A fake Drex that answers each `pN` with `scores[pageContent]`. */
function scoring(scores: Record<string, number>) {
  return fakeDrex(
    Array.from({ length: 10 }, () => (body: any) => {
      const answers: Record<string, unknown> = {};
      for (const [id, q] of Object.entries<any>(body.questions)) {
        const passage = q.instructions.split("Passage:\n")[1];
        answers[id] = { type: "noul", noul: scores[passage] ?? 0 };
      }
      return { body: okBody(body, answers) };
    }),
  );
}

function rerank(fetch: typeof globalThis.fetch, fields: NaceRerankFields = {}) {
  return new NaceRerank(offline(fetch, fields as Record<string, unknown>));
}

const DOCS = [
  new Document({ pageContent: "a", metadata: { source: "1" }, id: "d1" }),
  new Document({ pageContent: "b", metadata: { source: "2" } }),
  new Document({ pageContent: "c", metadata: { source: "3" } }),
];

describe("NaceRerank", () => {
  it("asks one noul per passage about the query, in one request", async () => {
    const drex = scoring({});
    await rerank(drex.fetch, { instructions: "Is this about billing?" }).compressDocuments(
      DOCS,
      "refunds",
    );
    expect(drex.requests).toHaveLength(1);
    const [request] = drex.requests;
    expect(request!.url).toBe("https://drex.test/v1/systemone");
    expect(request!.body.model).toBe("drex-latest");
    expect(request!.body.state).toEqual({ question: "refunds" });
    expect(request!.body.questions).toEqual({
      p0: { type: "noul", instructions: "Is this about billing?\n\nPassage:\na" },
      p1: { type: "noul", instructions: "Is this about billing?\n\nPassage:\nb" },
      p2: { type: "noul", instructions: "Is this about billing?\n\nPassage:\nc" },
    });
  });

  it("uses the default instructions", async () => {
    const drex = scoring({});
    await rerank(drex.fetch).compressDocuments(DOCS.slice(0, 1), "q");
    expect(drex.requests[0]!.body.questions.p0.instructions).toBe(
      `${DEFAULT_RERANK_INSTRUCTIONS}\n\nPassage:\na`,
    );
  });

  it("sends its own client name", async () => {
    const drex = scoring({});
    await rerank(drex.fetch).compressDocuments(DOCS, "q");
    const { headers } = drex.requests[0]!;
    expect(headers.get("user-agent")).toBe(`langchain-nace-js-rerank/${VERSION}`);
    expect(headers.get("x-nace-client")).toBe(`langchain-nace-js-rerank/${VERSION}`);
  });

  it("ranks by probability, ties in retrieval order, as new documents with relevanceScore", async () => {
    const drex = scoring({ a: 0.2, b: 0.9, c: 0.2 });
    const before = structuredClone(DOCS.map((d) => ({ ...d })));
    const ranked = await rerank(drex.fetch).compressDocuments(DOCS, "q");
    expect(ranked.map((d) => [d.pageContent, d.metadata.relevanceScore])).toEqual([
      ["b", 0.9],
      ["a", 0.2],
      ["c", 0.2],
    ]);
    expect(ranked[1]!.id).toBe("d1");
    expect(ranked[1]!.metadata.source).toBe("1");
    expect(ranked.every((d, i) => d !== DOCS[i])).toBe(true);
    expect(DOCS.map((d) => ({ ...d }))).toEqual(before);
  });

  it("keeps topN, and drops passages below minProbability", async () => {
    const scores = { a: 0.3, b: 0.9, c: 0.6 };
    const top = await rerank(scoring(scores).fetch, { topN: 2 }).compressDocuments(DOCS, "q");
    expect(top.map((d) => d.pageContent)).toEqual(["b", "c"]);
    const kept = await rerank(scoring(scores).fetch, { minProbability: 0.6 }).compressDocuments(
      DOCS,
      "q",
    );
    expect(kept.map((d) => d.pageContent)).toEqual(["b", "c"]);
    const both = await rerank(scoring(scores).fetch, {
      topN: 1,
      minProbability: 0.95,
    }).compressDocuments(DOCS, "q");
    expect(both).toEqual([]);
  });

  it("splits more than 512 passages into concurrent requests of at most 512", async () => {
    const docs = Array.from({ length: 1030 }, (_, i) => new Document({ pageContent: `d${i}` }));
    const drex = scoring({ d1029: 1, d0: 0.5 });
    const ranked = await rerank(drex.fetch).compressDocuments(docs, "q");
    expect(drex.requests.map((r) => Object.keys(r.body.questions).length)).toEqual([512, 512, 6]);
    expect(Object.keys(drex.requests[2]!.body.questions)).toEqual([
      "p0",
      "p1",
      "p2",
      "p3",
      "p4",
      "p5",
    ]);
    expect(ranked).toHaveLength(1030);
    expect(ranked.slice(0, 3).map((d) => d.pageContent)).toEqual(["d1029", "d0", "d1"]);
  });

  it("returns [] for no documents without a request", async () => {
    const drex = scoring({});
    expect(await rerank(drex.fetch).compressDocuments([], "q")).toEqual([]);
    expect(drex.requests).toHaveLength(0);
  });

  it.each([
    ["a missing answer", { p0: { type: "noul", noul: 0.5 } }],
    ["an answer of another type", { p0: { type: "noul", noul: 0.5 }, p1: { type: "score" } }],
    ["a probability above 1", { p0: { type: "noul", noul: 0.5 }, p1: { type: "noul", noul: 2 } }],
  ])("refuses %s", async (_, answers) => {
    const drex = fakeDrex([(body) => ({ body: okBody(body, answers) })]);
    await expect(rerank(drex.fetch).compressDocuments(DOCS.slice(0, 2), "q")).rejects.toThrow(
      NaceAPIResponseValidationError,
    );
  });

  it.each<[string, NaceRerankFields]>([
    ["topN 0", { topN: 0 }],
    ["fractional topN", { topN: 1.5 }],
    ["minProbability above 1", { minProbability: 1.1 }],
    ["minProbability NaN", { minProbability: Number.NaN }],
    ["blank instructions", { instructions: "  " }],
  ])("rejects %s", (_, fields) => {
    expect(() => rerank(scoring({}).fetch, fields)).toThrow(NaceError);
  });

  it("rejects a blank query before sending", async () => {
    const drex = scoring({});
    await expect(rerank(drex.fetch).compressDocuments(DOCS, " ")).rejects.toThrow(NaceError);
    expect(drex.requests).toHaveLength(0);
  });
});
