import type { Callbacks } from "@langchain/core/callbacks/manager";
import { Document, type DocumentInterface } from "@langchain/core/documents";
import { BaseDocumentCompressor } from "@langchain/core/retrievers/document_compressors";

import { NaceClassifier, type NaceClassifierFields } from "./classifier.js";
import { NaceError } from "./errors.js";
import type { Questions } from "./types.js";
import { VERSION } from "./version.js";

export const DEFAULT_RERANK_INSTRUCTIONS = "Does this passage help answer the question?";

/** Drex answers at most 512 questions per request; longer document lists are split. */
const MAX_PASSAGES_PER_REQUEST = 512;

/** Its own client name, so Nace counts reranking apart from classification. */
const RERANK_CLIENT_NAME = `langchain-nace-js-rerank/${VERSION}`;

class RerankClassifier extends NaceClassifier {
  protected override get clientName(): string {
    return RERANK_CLIENT_NAME;
  }
}

export interface NaceRerankFields
  extends Omit<NaceClassifierFields, "questions" | "maxConcurrency"> {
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
 * probability, highest first, with it as `metadata.relevanceScore`. A passage's
 * probability depends only on the query and that passage, not on the other candidates,
 * so `minProbability` means the same on every query.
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
    const chunks: DocumentInterface[][] = [];
    for (let start = 0; start < documents.length; start += MAX_PASSAGES_PER_REQUEST) {
      chunks.push(documents.slice(start, start + MAX_PASSAGES_PER_REQUEST));
    }
    const probabilities = (
      await Promise.all(chunks.map((chunk) => this.probabilities(chunk, query, callbacks)))
    ).flat();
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

  /** One request: the query as state and a yes/no question per passage, named `p0`, `p1`, ... */
  protected async probabilities(
    documents: DocumentInterface[],
    query: string,
    callbacks?: Callbacks,
  ): Promise<number[]> {
    const questions: Questions = {};
    documents.forEach((document, i) => {
      questions[`p${i}`] = {
        type: "noul",
        instructions: `${this.instructions}\n\nPassage:\n${document.pageContent}`,
      };
    });
    // The classifier checks that every `pN` came back as a noul with a probability in [0, 1].
    const response = await this.classifier.invoke(
      { question: query },
      { callbacks, runName: "NaceRerank", questions },
    );
    return documents.map((_, i) => response.nouls[`p${i}`]!.noul);
  }
}
