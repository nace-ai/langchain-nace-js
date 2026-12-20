import { Document } from "@langchain/core/documents";
import { describe, expect, it } from "vitest";

import {
  DEFAULT_RERANK_INSTRUCTIONS,
  NaceAPIResponseValidationError,
  NaceBadRequestError,
  NaceError,
  NaceRerank,
  type NaceRerankFields,
  VERSION,
} from "../../src/index.js";
import {
  chunkPassages,
  MAX_PASSAGE_BYTES_PER_REQUEST,
  MAX_PASSAGES_PER_REQUEST,
} from "../../src/rerank.js";
import { fakeDrex, offline, okBody, type Reply } from "./helpers.js";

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

  it("reads a missing pageContent as an empty passage and any other value as a string", async () => {
    const drex = scoring({ "": 0.1, "42": 0.7 });
    const docs = [
      { metadata: {} } as unknown as Document,
      { pageContent: 42, metadata: {} } as unknown as Document,
    ];
    const ranked = await rerank(drex.fetch).compressDocuments(docs, "q");
    const questions = drex.requests[0]!.body.questions;
    expect(questions.p0.instructions).toBe(`${DEFAULT_RERANK_INSTRUCTIONS}\n\nPassage:\n`);
    expect(questions.p1.instructions).toBe(`${DEFAULT_RERANK_INSTRUCTIONS}\n\nPassage:\n42`);
    expect(ranked.map((d) => d.metadata.relevanceScore)).toEqual([0.7, 0.1]);
  });

  it("splits by size too, and maps every answer back to its document across uneven requests", async () => {
    // 3 passages of ~250 KB fill a 600 KB request two at a time; the small ones follow.
    const big = (i: number) => `big${i} ${"x".repeat(250_000)}`;
    const texts = [big(0), "s0", big(1), big(2), "s1", "s2", big(3)];
    const scores = Object.fromEntries(texts.map((t, i) => [t, (i + 1) / 10]));
    const drex = scoring(scores);
    const docs = texts.map((pageContent, i) => new Document({ pageContent, id: `d${i}` }));
    const ranked = await rerank(drex.fetch).compressDocuments(docs, "q");
    const sizes = drex.requests.map((r) => Object.keys(r.body.questions).length);
    expect(sizes).toEqual([3, 4]);
    for (const request of drex.requests) {
      expect(
        new TextEncoder().encode(JSON.stringify(request.body.questions)).byteLength,
      ).toBeLessThan(MAX_PASSAGE_BYTES_PER_REQUEST + 1_000);
    }
    expect(ranked.map((d) => [d.id, d.metadata.relevanceScore])).toEqual(
      [6, 5, 4, 3, 2, 1, 0].map((i) => [`d${i}`, (i + 1) / 10]),
    );
  });

  it("keeps at most 8 requests in flight by default, and maxConcurrency when set", async () => {
    for (const [fields, expected] of [
      [{}, 8],
      [{ maxConcurrency: 2 }, 2],
    ] as const) {
      let inFlight = 0;
      let peak = 0;
      const drex = fakeDrex(
        Array.from({ length: 12 }, () => (body: any): Reply => {
          inFlight += 1;
          peak = Math.max(peak, inFlight);
          setTimeout(() => (inFlight -= 1), 20);
          return { body: okBody(body), delayMs: 20 };
        }),
      );
      // Each passage is over half the size budget, so each goes in its own request.
      const docs = Array.from(
        { length: 12 },
        (_, i) => new Document({ pageContent: `${i}${"y".repeat(320_000)}` }),
      );
      const ranked = await rerank(drex.fetch, fields).compressDocuments(docs, "q");
      expect(drex.requests).toHaveLength(12);
      expect(ranked).toHaveLength(12);
      expect(peak).toBe(expected);
    }
  });

  it("rejects at the first failed request and never sends the requests not yet started", async () => {
    const drex = fakeDrex([
      { status: 400, body: { error: { message: "bad" } }, delayMs: 5 },
      ...Array.from(
        { length: 19 },
        () =>
          (body: any): Reply => ({ body: okBody(body), delayMs: 50 }),
      ),
    ]);
    const docs = Array.from(
      { length: 20 },
      (_, i) => new Document({ pageContent: `${i}${"z".repeat(320_000)}` }),
    );
    await expect(
      rerank(drex.fetch, { maxRetries: 0 }).compressDocuments(docs, "q"),
    ).rejects.toBeInstanceOf(NaceBadRequestError);
    await new Promise((resolve) => setTimeout(resolve, 150));
    // Only the first 8 were ever sent: the failure stopped the other 12.
    expect(drex.requests).toHaveLength(8);
  });
});

describe("chunkPassages", () => {
  it("closes a request at 512 passages", () => {
    expect(chunkPassages(Array(512).fill("a"))).toEqual([[0, 512]]);
    expect(chunkPassages(Array(513).fill("a"))).toEqual([
      [0, 512],
      [512, 513],
    ]);
    expect(MAX_PASSAGES_PER_REQUEST).toBe(512);
  });

  it("closes a request before it passes 600,000 bytes", () => {
    const passages = Array(300).fill("w".repeat(4_000));
    const chunks = chunkPassages(passages);
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    expect(chunks[0]).toEqual([0, 150]);
    expect(chunks.flat()).toEqual([0, 150, 150, 300]);
    for (const [start, end] of chunks) {
      expect((end - start) * 4_000).toBeLessThanOrEqual(MAX_PASSAGE_BYTES_PER_REQUEST);
    }
  });

  it("sends an oversize passage alone, in order", () => {
    const huge = "h".repeat(MAX_PASSAGE_BYTES_PER_REQUEST + 1);
    expect(chunkPassages(["a", "b", huge, "c"])).toEqual([
      [0, 2],
      [2, 3],
      [3, 4],
    ]);
    expect(chunkPassages([huge])).toEqual([[0, 1]]);
  });

  it("counts UTF-8 bytes, not characters", () => {
    // "é" is 2 bytes and "😀" is 4, so each passage here is 20 bytes: two fill a 40-byte budget.
    expect(chunkPassages(["é".repeat(10), "é".repeat(10), "é".repeat(10)], 512, 40)).toEqual([
      [0, 2],
      [2, 3],
    ]);
    expect(chunkPassages(["😀".repeat(5), "😀".repeat(5), "a"], 512, 40)).toEqual([
      [0, 2],
      [2, 3],
    ]);
  });
});
