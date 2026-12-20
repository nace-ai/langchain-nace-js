import type { Callbacks } from "@langchain/core/callbacks/manager";
import { Document, type DocumentInterface } from "@langchain/core/documents";
import { BaseDocumentCompressor } from "@langchain/core/retrievers/document_compressors";

import {
  NaceClassifier,
  type NaceClassifierCallOptions,
  type NaceClassifierFields,
} from "./classifier.js";
import { NaceBatchStoppedError, NaceError } from "./errors.js";
import type { ClassificationResponse, Questions } from "./types.js";
import { VERSION } from "./version.js";

export const DEFAULT_RERANK_INSTRUCTIONS = "Does this passage help answer the question?";

/** Drex answers at most 512 questions per request; longer document lists are split. */
export const MAX_PASSAGES_PER_REQUEST = 512;

/**
 * Drex also caps a whole request at 262,144 tokens on drex-max-v2 (about 4 UTF-8 bytes
 * per token) and 4 MiB; 600,000 bytes of questions stays well inside both, with room
 * for the query.
 */
export const MAX_PASSAGE_BYTES_PER_REQUEST = 600_000;

const utf8 = new TextEncoder();

/**
 * Split passages, in order, into requests of at most `maxCount` passages and
 * `maxBytes` UTF-8 bytes of question instructions. A request closes when the next
 * passage would take it past either limit. A passage larger than `maxBytes` on its
 * own goes alone in its own request, untruncated, for Drex to answer or refuse.
 * Returns the index ranges `[start, end)`.
 */
export function chunkPassages(
  instructions: readonly string[],
  maxCount: number = MAX_PASSAGES_PER_REQUEST,
  maxBytes: number = MAX_PASSAGE_BYTES_PER_REQUEST,
): [number, number][] {
  const chunks: [number, number][] = [];
  let start = 0;
  let bytes = 0;
  instructions.forEach((text, i) => {
    const size = utf8.encode(text).byteLength;
    if (i > start && (i - start >= maxCount || bytes + size > maxBytes)) {
      chunks.push([start, i]);
      start = i;
      bytes = 0;
    }
    bytes += size;
  });
  if (instructions.length > start) chunks.push([start, instructions.length]);
  return chunks;
}

/** Its own client name, so Nace counts reranking apart from classification. */
const RERANK_CLIENT_NAME = `langchain-nace-js-rerank/${VERSION}`;

/** Shared by the requests of one `compressDocuments` call: the first failure stops the rest. */
interface RerankRun {
  failed: boolean;
  error?: unknown;
  controller: AbortController;
}

type RerankCallOptions = Partial<NaceClassifierCallOptions> & { rerankRun?: RerankRun };

class RerankClassifier extends NaceClassifier {
  protected override get clientName(): string {
    return RERANK_CLIENT_NAME;
  }

  /**
   * The classifier's `batch` stops at once only after a 401, 402 or 403. A rerank
   * needs every request, so any failure stops it: requests not yet sent are not sent,
   * and requests in flight are aborted.
   */
  protected override async classify(
    state: Parameters<NaceClassifier["invoke"]>[0],
    options?: RerankCallOptions,
  ) {
    const run = options?.rerankRun;
    if (run?.failed) {
      throw new NaceBatchStoppedError(
        "Not sent: another request of this rerank failed, and the ranking needs every one.",
        { cause: run.error },
      );
    }
    try {
      return await super.classify(state, options);
    } catch (error) {
      if (run && !run.failed) {
        run.failed = true;
        run.error = error;
        run.controller.abort(error);
      }
      throw error;
    }
  }
}

export interface NaceRerankFields extends Omit<NaceClassifierFields, "questions"> {
  /** Keep at most this many documents. Unset keeps every document that passes `minProbability`. */
  topN?: number;
  /** Drop documents whose probability is below this (0 to 1). Unset drops none. */
  minProbability?: number;
  /** The yes/no question asked about each passage. */
  instructions?: string;
}

/**
 * Rerank retrieved documents with a Drex decision model instead of a cross-encoder or an LLM.
 *
 * Every document becomes one yes/no question about the query ("Does this passage help
 * answer the question?"), all asked in one request. Documents come back by that
 * probability, highest first, with it as `metadata.relevanceScore`.
 *
 * Each passage gets its own probability of helping answer the query, so `minProbability`
 * can keep five passages, one, or none. The other passages in the request and their
 * order can shift a score slightly, so choose the threshold on representative queries
 * and pin the model (for example `drex-max-v2`) if you rely on it.
 *
 * A request holds at most 512 passages and 600,000 UTF-8 bytes of questions; longer
 * lists are split into several requests, at most `maxConcurrency` (default 8) in flight,
 * and the first failure stops the rest. A passage larger than that alone is sent in its
 * own request, untruncated, and Drex answers or refuses it.
 * A missing `pageContent` is read as `""`, and any other value as `String(value)`, as
 * `Document` does.
 *
 * @example
 * ```ts
 * const retriever = new ContextualCompressionRetriever({
 *   baseCompressor: new NaceRerank({ topN: 4, minProbability: 0.5 }),
 *   baseRetriever: vectorStore.asRetriever(20),
 * });
 * const docs = await retriever.invoke("How do I rotate an API key?");
 * docs[0].metadata.relevanceScore; // probability the passage helps
 * ```
 */
export class NaceRerank extends BaseDocumentCompressor {
  readonly topN: number | undefined;

  readonly minProbability: number | undefined;

  readonly instructions: string;

  protected readonly classifier: NaceClassifier;

  constructor(fields: NaceRerankFields = {}) {
    super();
    const { topN, minProbability, instructions = DEFAULT_RERANK_INSTRUCTIONS } = fields;
    if (topN !== undefined && !(Number.isInteger(topN) && topN >= 1)) {
      throw new NaceError("`topN` must be a positive integer.");
    }
    if (minProbability !== undefined && !(minProbability >= 0 && minProbability <= 1)) {
      throw new NaceError("`minProbability` must be between 0 and 1.");
    }
    if (typeof instructions !== "string" || !instructions.trim()) {
      throw new NaceError("`instructions` must not be empty.");
    }
    const { topN: _t, minProbability: _m, instructions: _i, ...classifierFields } = fields;
    this.topN = topN;
    this.minProbability = minProbability;
    this.instructions = instructions;
    this.classifier = new RerankClassifier(classifierFields);
  }

  /**
   * The documents most likely to help answer `query`, highest first, as new `Document`s
   * with `metadata.relevanceScore`. The inputs are left unchanged.
   *
   * @throws NaceAPIResponseValidationError when Drex doesn't answer every passage.
   */
  async compressDocuments(
    documents: DocumentInterface[],
    query: string,
    callbacks?: Callbacks,
  ): Promise<DocumentInterface[]> {
    if (typeof query !== "string" || !query.trim()) {
      throw new NaceError("NaceRerank needs a non-empty query.");
    }
    if (documents.length === 0) return [];
    const passages = documents.map(
      (document) => `${this.instructions}\n\nPassage:\n${String(document.pageContent ?? "")}`,
    );
    const chunks = chunkPassages(passages);
    const run: RerankRun = { failed: false, controller: new AbortController() };
    const configs: RerankCallOptions[] = chunks.map(([start, end]) => {
      const questions: Questions = {};
      for (let i = start; i < end; i += 1) {
        questions[`p${i - start}`] = { type: "noul", instructions: passages[i]! };
      }
      return {
        callbacks,
        runName: "NaceRerank",
        questions,
        signal: run.controller.signal,
        rerankRun: run,
      };
    });
    let responses: ClassificationResponse[];
    try {
      // The classifier's own `batch`: at most `maxConcurrency` requests in flight.
      responses = await this.classifier.batch(
        chunks.map(() => ({ question: query })),
        configs,
      );
    } catch (error) {
      // Report the failure that stopped the rerank, not an abort it caused.
      throw run.failed ? run.error : error;
    }
    // The classifier checks that every `pN` came back as a noul with a probability in [0, 1].
    const probabilities = chunks.flatMap(([start, end], c) =>
      Array.from({ length: end - start }, (_, i) => responses[c]!.nouls[`p${i}`]!.noul),
    );
    // `sort` is stable: ties keep the retriever's order.
    return documents
      .map((document, i) => ({ document, probability: probabilities[i]! }))
      .sort((a, b) => b.probability - a.probability)
      .filter(({ probability }) => probability >= (this.minProbability ?? 0))
      .slice(0, this.topN)
      .map(
        ({ document, probability }) =>
          new Document({
            pageContent: document.pageContent,
            metadata: { ...document.metadata, relevanceScore: probability },
            id: document.id,
          }),
      );
  }
}
