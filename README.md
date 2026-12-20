<p align="center">
  <a href="https://nace.ai"><picture><source media="(prefers-color-scheme: dark)" srcset="https://console.nace.ai/brand/nace-logo-white.svg"><img src="https://console.nace.ai/brand/nace-logo-black.svg" alt="Nace" height="40"></picture></a>
  &nbsp;&nbsp;&nbsp;
  <a href="https://www.langchain.com/langchain"><picture><source media="(prefers-color-scheme: dark)" srcset="https://cdn.prod.website-files.com/65b8cd72835ceeacd4449a53/6a9942640271f297cc0bd30b_LangChain_OSS%20Lockup_light%201-1.svg"><img src="https://cdn.prod.website-files.com/65b8cd72835ceeacd4449a53/6a994264a64b3afcdd880f66_LangChain_OSS%20Lockup_light%201.svg" alt="LangChain" height="40"></picture></a>
</p>

<h1 align="center">Drex for LangChain</h1>

<p align="center">
  <b>Calibrated decisions for LangChain.js agents, powered by <a href="https://console.nace.ai/docs">Drex</a>.</b><br/>
  Route requests, pick models and check tool calls before they run, with real probabilities instead of generated text.
</p>

<p align="center">
  <a href="https://www.npmjs.com/package/@nace-ai/langchain-nace"><img alt="npm" src="https://img.shields.io/npm/v/@nace-ai/langchain-nace?logo=npm&color=cb3837"></a>
  <a href="https://github.com/nace-ai/langchain-nace-js/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/nace-ai/langchain-nace-js/ci.yml?branch=main&label=CI&logo=github"></a>
  <a href="https://github.com/nace-ai/langchain-nace-js/actions/workflows/live.yml"><img alt="Live contract" src="https://img.shields.io/github/actions/workflow/status/nace-ai/langchain-nace-js/live.yml?branch=main&label=live%20contract&logo=github"></a>
  <img alt="Node 20+" src="https://img.shields.io/badge/node-%E2%89%A520-339933?logo=node.js&logoColor=white">
  <img alt="TypeScript" src="https://img.shields.io/badge/types-included-3178c6?logo=typescript&logoColor=white">
  <a href="https://github.com/nace-ai/langchain-nace-js/blob/main/LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
</p>

---

**Drex** is Nace's family of decision models. It reads text, JSON, LangChain messages and, on Drex Max, images. It answers typed questions (yes/no, pick one, score on a rubric) with a probability for every option. This package brings it to LangChain.js:

|                                             |                                                                                                                                                                 |
| ------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 🧭 **`NaceClassifier`**                     | A Runnable that answers many questions about one state in a single request, with full probabilities, usage and a request id.                                    |
| 🔀 **`NaceRouter` / `naceConditionalEdge`** | Route LCEL chains and LangGraph graphs on Drex's choice; send unsure cases to a person.                                                                         |
| 🏅 **`NaceRerank`**                         | Rerank a retriever's documents by Drex's probability that each one helps answer the question; drop the ones below a threshold.                                  |
| 📄 **`NaceDocumentLoader`**                 | Parse a document (URL, local file or bytes) into Markdown `Document`s, whole or chunked by page or section, with NDI.                                           |
| 🧾 **`NaceExtractTool`**                    | Extract JSON-Schema fields from a document; each field comes with its status, confidence and quoted source text.                                                |
| 🔎 **`NaceSearchTool`**                     | Answer a question over an ingested workspace's files, with the answer, its confidence and the evidence it cites.                                                |
| 🛡️ **`naceAutoModeMiddleware`**             | Check every tool call before it runs: allow, ask a person, or block. Remembers the user's original request, reads screenshots, and blocks if Drex can't answer. |
| 💸 **`naceModelRouterMiddleware`**          | Pick the cheapest chat model that can handle each run; escalate when unsure.                                                                                    |
| 🔁 **Drop-in for `@langchain/typesafe`**    | Change the imports and the API key; your code keeps working.                                                                                                    |

**Contents:** [Install](#install) · [Quickstart](#quickstart) · [Switching from TypeSafe](#switching-from-langchaintypesafe) · [Models](#models) · [Images](#images-drex-max) · [Routing](#routing) · [Reranking](#rerank-retrieved-documents) · [Documents (NDI)](#documents-ndi) · [Agent middleware](#agent-middleware-experimental) · [Backends](#backends) · [Errors](#errors) · [Tracing](#tracing) · [Development](#development)

## Install

```bash
npm install @nace-ai/langchain-nace @langchain/core
npm install langchain @langchain/langgraph   # only for @nace-ai/langchain-nace/middleware
export NACE_API_KEY=nace_sk_...
```

Use 0.1.1 or later. Version 0.1.0 was withdrawn from npm.

- **Node 20 or later.** ESM and CommonJS, with TypeScript types.
- **Peers:** `@langchain/core` ≥ 1.2.16; for the middleware, `langchain` ≥ 1.3.0 and `@langchain/langgraph`.
- **One copy of `@langchain/core` and `@langchain/langgraph`.** If your package manager installs two, add `overrides`/`resolutions`. With two copies, a `Command` from one isn't recognized by agents built on the other, so resuming after a person answers fails.

Looking for Python? The `langchain-nace` package is on [PyPI](https://pypi.org/project/langchain-nace/).

## Quickstart

```ts
import { NaceClassifier } from "@nace-ai/langchain-nace";

const classifier = new NaceClassifier({
  model: "drex-latest",
  questions: {
    refund: { type: "noul", instructions: "Is the customer asking for a refund?" },
    team: {
      type: "choice",
      instructions: "Which team should handle this?",
      criteria: { billing: "Payments and refunds", technical: "Bugs" },
    },
    mood: {
      type: "score",
      instructions: "How upset is the customer?",
      criteria: ["calm", "annoyed", "furious"],
    },
  },
});

const response = await classifier.invoke(
  "I was charged twice for March and I'm annoyed. Please refund one.",
);
response.nouls.refund.noul; // 0.98: probability of yes
response.choices.team.probabilities; // { billing: 0.99, technical: 0.01 }
response.scores.mood.score; // 1.1: expected level
response.requestId; // quote it in support requests
```

| Question | Ask                                       | Get back                                                                   |
| -------- | ----------------------------------------- | -------------------------------------------------------------------------- |
| `noul`   | a yes/no proposition                      | `noul`: the probability of yes                                             |
| `choice` | pick one of your labels                   | `choice`, `confidence`, and `probabilities` for every label                |
| `score`  | a level on an ordered rubric (low → high) | `score` (may fall between levels), `legend`, `probabilities`, `confidence` |

All questions about one state go in one request, and answers keep their full probabilities, so thresholds stay in your code. The state can be a string, any JSON, a LangChain message, or messages anywhere inside objects and arrays. `batch` works as on any Runnable; it runs at most 8 requests at once unless you set `maxConcurrency`. To ask different questions on one call, pass `{ questions }` in the call options.

## Switching from `@langchain/typesafe`

Change the imports and set `NACE_API_KEY`. Question objects, constructor options, response fields, middleware names and middleware options all stay the same:

```diff
- import { TypeSafeClassifier } from "@langchain/typesafe";
- import { autoModeMiddleware, modelRouterMiddleware } from "@langchain/typesafe/middleware";
+ import { NaceClassifier } from "@nace-ai/langchain-nace";
+ import { autoModeMiddleware, modelRouterMiddleware } from "@nace-ai/langchain-nace/middleware";
```

| `@langchain/typesafe`                                                                                                  | `@nace-ai/langchain-nace`                                     |
| ---------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `TypeSafeClassifier`                                                                                                   | `NaceClassifier` (default model `drex-latest`)                |
| question objects; `Noul`, `Choice`, `Score`                                                                            | the same                                                      |
| constructor options (`questions`, `model`, `apiKey`, `baseUrl`, `timeout`, `fetch`, `maxRetries`, `maxConcurrency`, …) | the same                                                      |
| `model`, `answers`, `usage`, `requestId`, `nouls`, `choices`, `scores`                                                 | the same, plus `evaluationTimeMs`, `usage.imageTokens`, `raw` |
| `modelRouterMiddleware({ choices, instructions, classifierOptions })`                                                  | the same; the decision is in state under `modelRoute`         |
| `autoModeMiddleware({ tools, instructions, criteria, blockedMessage, classifierOptions })`                             | the same                                                      |
| `TypeSafe*Error`                                                                                                       | `Nace*Error`, with `.isInstance()`                            |
| `TYPESAFE_API_KEY`, `TYPESAFE_BASE_URL`                                                                                | `NACE_API_KEY`, `NACE_BASE_URL`                               |

What behaves differently, on purpose:

- **Different model, different numbers.** Thresholds tuned on Jev's probabilities may need retuning.
- **The timeout is 60 s** (TypeSafe: 30 s), because Drex may take up to 55 s.
- **The tool gate asks more.** Besides your `instructions`/`criteria` question, which still blocks at 0.5, Drex scores the risk and answers "destructive?" and "did the user ask for this?". The gate can also ask a person (see below).
- **The model router doesn't throw.** When Drex fails or isn't confident it uses the strongest model; with no user message, the agent's own model.
- **`dangerouslyAllowBrowser` defaults to `false`.**

## Models

| Model                           | Reads                 | Questions per request |
| ------------------------------- | --------------------- | --------------------- |
| **`drex-latest`** (recommended) | text, JSON and images | up to 512             |

The package default is `drex-latest`, Drex's alias for its newest model (`drex-max-v2` today). Any other model id is sent as given (including models released later). Drex enforces each model's limits, and its errors say what to change. Pin a model with `model` or `NACE_DEFAULT_DECISION_MODEL`. `drex-latest` moves to the newest model with each Drex release, so pin a version such as `drex-max-v2` if you need results that never change.

## Images (Drex Max)

```ts
const damage = new NaceClassifier({
  questions: {
    damaged: {
      type: "choice",
      instructions: "Which image shows damage?",
      criteria: { "Image 1": null, "Image 2": null },
    },
  },
});
await damage.invoke("Two product photos.", {
  images: [readFileSync("a.png"), "data:image/jpeg;base64,..."],
});
```

- **Accepted:**
  - bytes (`Buffer`, `Uint8Array`, `ArrayBuffer`), file paths, base64 and data URLs;
  - LangChain image blocks (`{ type: "image", data, mimeType }`, `source_type: "base64"`, `image_url`);
  - provider blocks: OpenAI `input_image`, Anthropic `source`, Google `media`;
  - files uploaded with [`nace-sdk`](https://www.npmjs.com/package/nace-sdk).
- **Images inside messages** are moved to `images` automatically and referred to as "Image N". This works for message objects and for plain `{ role, content: [...] }` objects.
- **Never dropped silently.** Remote URLs are refused, because Drex doesn't fetch them.

## Routing

```ts
import { NaceRouter } from "@nace-ai/langchain-nace";

const router = new NaceRouter({
  question: {
    type: "choice",
    instructions: "Which team?",
    criteria: { billing: null, technical: null },
  },
  state: (input: { text: string }) => input.text,
  minConfidence: 0.6,
  fallback: "human",
});
const chain = router.branch(
  { billing: billingChain, technical: techChain, human: escalate },
  escalate,
);
```

**LangGraph:** `naceConditionalEdge({ question, state, minConfidence: 0.7 })` is a path function for `addConditionalEdges`. Below the threshold it returns `"human_review"`, so that node can `interrupt()` for a person. See [`examples/langgraph-router.ts`](https://github.com/nace-ai/langchain-nace-js/blob/main/examples/langgraph-router.ts).

## Rerank retrieved documents

`NaceRerank` is a document compressor. For each retrieved passage it asks Drex one yes/no question, "Does this passage help answer the question?", and sorts the passages by the probability of yes. All passages go in one request when they fit: a request holds at most 512 passages and 600,000 UTF-8 bytes of questions (inside Drex's 512-question, 4 MiB and per-model token limits), so longer lists are split into several requests, at most `maxConcurrency` (default 8) in flight, and the first failure stops the rest and rejects. A passage larger than 600,000 bytes on its own is sent alone, untruncated, and Drex answers or refuses it. Each returned document is a new `Document` with that probability as `metadata.relevanceScore`.

```ts
import { ContextualCompressionRetriever } from "@langchain/classic/retrievers/contextual_compression";
import { NaceRerank } from "@nace-ai/langchain-nace";

const retriever = new ContextualCompressionRetriever({
  baseCompressor: new NaceRerank({ topN: 4, minProbability: 0.5 }),
  baseRetriever: vectorStore.asRetriever(20),
});
const docs = await retriever.invoke("How do I rotate an API key?");
docs[0].metadata.relevanceScore; // 0.98
```

- **`minProbability`** drops passages below it. Each passage gets its own probability of helping answer the query, so a threshold can keep five passages, one, or none. The other passages in the request and their order can shift a score slightly, so choose the threshold on representative queries and pin the model (for example `drex-max-v2`) if you rely on it.
- **`topN`** keeps at most that many; unset keeps every passage that passes the threshold.
- **`instructions`** replaces the question asked about each passage. Model, key, endpoint and `maxConcurrency` options are the classifier's (default model `drex-latest`, an alias that moves to Drex's newest model on announced dates).
- A document whose `pageContent` is missing is ranked as an empty passage, and any other non-string value as `String(value)`, as LangChain's `Document` does.

See [`examples/rerank.ts`](https://github.com/nace-ai/langchain-nace-js/blob/main/examples/rerank.ts).

## Documents (NDI)

**NDI** is Nace Document Intelligence: the cloud service that parses, extracts and answers questions over documents. The three components below run in the same process as the classifier, read the same `NACE_API_KEY`, and follow the same rules as [Credentials and custom providers](#credentials-and-custom-providers).

```ts
import { NaceDocumentLoader } from "@nace-ai/langchain-nace";

const loader = new NaceDocumentLoader({
  source: "https://example.com/invoice.pdf", // or a local file path
  chunking: "page", // "none" (default), "page" or "section"
});
const documents = await loader.load(); // Document[] with Markdown and metadata
```

Bytes also work, but they carry no name, so they need `fileName` with the extension (a `File` carries its own):

```ts
import { readFileSync } from "node:fs";
import { NaceDocumentLoader } from "@nace-ai/langchain-nace";

const loader = new NaceDocumentLoader({
  source: readFileSync("invoice.pdf"), // Buffer, Uint8Array, Blob or File
  fileName: "invoice.pdf",
});
```

```ts
import { NaceExtractTool } from "@nace-ai/langchain-nace";

const extract = new NaceExtractTool({
  extractionSchema: {
    type: "object",
    properties: { invoice_number: { type: "string" }, total: { type: "number" } },
  },
  instructions: "Extract the invoice fields.",
});
const message = await extract.invoke({
  name: "nace_extract",
  args: { source: "https://example.com/invoice.pdf" },
  id: "call_1",
  type: "tool_call",
});
const { data, fields } = JSON.parse(message.content as string);
message.artifact; // the raw NDI result
```

```ts
import { NaceSearchTool } from "@nace-ai/langchain-nace";

const search = new NaceSearchTool({ workspaceId: "<an ingested workspace's id>" });
const message = await search.invoke({
  name: "nace_search",
  args: { query: "What is the total due on the last invoice?" },
  id: "call_2",
  type: "tool_call",
});
const { answer, confidence, evidences, exhausted } = JSON.parse(message.content as string);
```

- **Server side only.** The `/v1` routes send no CORS headers, so the components do not work in a browser page.
- **Clean-up.** The loader and the extract tool delete the uploaded file and the job after the read; the search tool deletes its job. A failed clean-up gives a `console.warn`, not an error.
- **Uploads.** A local file or bytes go straight to the document service with an upload token. That request has the upload token and the `User-Agent` header, but not the API key and not `X-Nace-Client`.
- **`allowLocalFiles` is off by default** because the model controls the tool input.
- **The extraction schema is a JSON Schema subset** (no `$ref`, `anyOf`, `format`).
- **Parse output and search answers are untrusted data:** they can repeat instructions that are in a document.
- **Signed source URLs.** The loader's `source` field and the `source` metadata keep a URL without its query, which on a signed link is a credential; NDI itself still receives the full URL.
- **`timeout` bounds the whole job.** The create, the polls and the content download run under a signal that aborts at the deadline; anything still in flight fails with `NaceAPITimeoutError`, and the job is deleted when its ID is known (which cancels it); a create that times out before Nace returns a job ID leaves nothing to delete. The deadline is best-effort: a request already in flight, one of the SDK's retries or the clean-up delete can still run slightly past it.
- **Partial answers.** An agent search that runs out of steps still succeeds, with `exhausted: true` in the content; treat that answer as partial.
- **`503 job_pending`.** A create that ends this way raises an error that carries the request's `idempotencyKey`, and the job may be running and billed once. The tools cannot resume it: a retried tool call mints a fresh key and starts a second job. To resume, call the document service with `nace-sdk` yourself and pass that key as `idempotency_key` with the same request body — for example `client.documents.extract({ ...same params, idempotency_key: error.idempotencyKey })`.
- **Large results.** A document result over 1 MiB is read in full from NDI's download link; a `text`-only parse keeps its preview instead (the link carries Markdown) and logs one `console.warn`; a workbook result over 1 MiB is refused with an error that says to parse fewer sheets or pages.
- **Zero-retention accounts:** use URL sources (NDI refuses uploads without a workspace bound to the account's own storage).
- **There is no retriever.** Automatic search returns one generated answer and the quotes it cites, not the passages that match a query; a retriever made from its evidences would give a second LLM a partial context and hide the answer NDI already made. A tool gives the agent the answer and the evidence together.
- **NDI is not available through OpenRouter.** The rules of "Credentials and custom providers" apply.

## Agent middleware (experimental)

```ts
import { MemorySaver } from "@langchain/langgraph";
import { createAgent } from "langchain";
import {
  naceAutoModeMiddleware,
  naceModelRouterMiddleware,
} from "@nace-ai/langchain-nace/middleware";

const router = naceModelRouterMiddleware({
  choices: {
    fast: { model: "anthropic:claude-haiku-5-5", criteria: "Short lookups" },
    strong: { model: "anthropic:claude-sonnet-5-5", criteria: "Multi-step changes" },
  },
  instructions: "Pick the cheapest model that can do this safely.",
});
const gate = naceAutoModeMiddleware({ model: "drex-latest", screenshots: true }); // reads the screenshots

const agent = createAgent({
  model: "anthropic:claude-haiku-5-5",
  tools,
  middleware: [router, gate],
  checkpointer: new MemorySaver(), // lets the gate pause for a person
});
```

### `naceAutoModeMiddleware`: the tool gate

Before each tool call, Drex gets one request with:

- the user's **original request**, kept however long the run gets;
- the latest user message and the last 20 messages;
- the tool call and its description;
- with `screenshots: true` and Drex Max, the newest screenshots.

It answers three questions: a risk score, "destructive?" and "did the user ask for this?". The default `thresholdPolicy()` then decides:

| Decision            | When                                          |
| ------------------- | --------------------------------------------- |
| 🛑 **Block**        | risk ≥ 0.75, or destructive and not asked for |
| ✋ **Ask a person** | risk ≥ 0.4, or destructive and asked for      |
| ✅ **Allow**        | otherwise                                     |
- **Asking a person** raises a LangGraph `interrupt` with a `{ type: "nace_tool_approval", name, args, verdict, … }` value. Resume with `new Command({ resume })`, where `resume` is `{ type: "approve" }`, `{ type: "reject", message }` or `{ type: "edit", args }`.
  - Asking needs a checkpointer. Without one the call is blocked, and the message says so. Use `askHuman: false` to always block instead.
- **If Drex can't answer, the call is blocked** (`onError: "block"`). A screenshot Drex can't read is dropped, and the check runs again without it.
  - With `onError: "throw"`, a failed check (including a `screenshots` function that throws) fails the run, and retrying the run (`invoke(null)`) checks again. In a run with a `thread_id`, LangGraph doesn't let an outer middleware catch it and continue: `agent.invoke` rejects with the error itself (for example a `NaceAPIError`), or with an `AggregateError` whose `errors` include it when an outer middleware keeps scheduling tasks after catching it. Without a `thread_id`, or outside a LangGraph run, the gate decides directly, and its error is an ordinary error that outer middleware may catch.
  - With `onError: "block"` the block is saved like any other decision, so a resume replays the same block without capturing screenshots or asking Drex again.
- **Everything is replaceable:** pass `questions`, `thresholdPolicy({ ... })`, or your own `(verdict) => GateDecision`.
- **Resuming:** each checked call's decision is saved in the agent's checkpoint, as a LangGraph task named `NaceGateDecision`: Drex's answer, the decision, and a digest of what Drex saw (never screenshots or keys). A resume, on any worker, replays that decision and does not ask Drex again. If the conversation, the tool call, the screenshots or the policy's decision changed while the call was paused, the call is blocked and must be requested again, and so it is when the current screenshots can't be captured to compare; an earlier answer can't authorize something else. Completed calls and new turns are checked again.
  - Editing the paused state (for example with `updateState`) or resuming an earlier checkpoint makes LangGraph run the tool call as a new task, so the gate checks it again as a new call. A plain resume value waiting for it blocks the call, and answers addressed by id to the earlier pause don't carry over (neither an approval nor a rejection).
  - A custom `GateDecision` needs an `id` to be resumed after a pause; without one the call is blocked and must be requested again.
  - With a checkpointer, each checked call adds one checkpoint write, and the task appears in traces and in the `updates`, `tasks` and `debug` stream modes.
  - Approving several parallel calls needs `createAgent`'s default `version: "v2"`.
  - On a resume, LangGraph runs the tool step again from the start, so the code around the gate must call LangGraph tasks and interrupts in the same order every time. Put the gate first in `middleware`, before any retry middleware, so a retried tool is checked once: a retry wrapped around the gate can resume an earlier decision when the tool fails only sometimes. A `screenshots` function must not call LangGraph `task()` or `interrupt()`.

### `naceModelRouterMiddleware`: the model picker

The router picks the model once per run. Below `minConfidence` (default 0.6), or if Drex can't be reached, it uses `escalateTo`: the last choice by default, so list choices cheapest first. The decision and probabilities are kept in state under `modelRoute`.

[`examples/support-agent.ts`](https://github.com/nace-ai/langchain-nace-js/blob/main/examples/support-agent.ts) runs four live scenarios:
- an allowed read;
- a blocked unrequested delete;
- a person approving a requested delete;
- a screenshot-based block on a computer-use click.

## Backends

| Backend                   | `baseUrl`                      | Notes                                                                   |
| ------------------------- | ------------------------------ | ----------------------------------------------------------------------- |
| Nace (default)            | `https://console.nace.ai`      | or `NACE_BASE_URL`                                                      |
| OpenRouter                | `https://openrouter.ai/api/v1` | model `nace-ai/drex-max-v2`; images are sent the way OpenRouter expects |
| TypeSafe-compatible hosts | the host's System One root     | same request format as Nace                                             |

Every request sends `User-Agent` and `X-Nace-Client: langchain-nace-js/<version>`. On OpenRouter it also sends `HTTP-Referer` and `X-OpenRouter-Title`.

Custom `defaultHeaders` are sent on requests but omitted from object inspection and serialized classifiers because they may contain credentials. Construct a new classifier with those headers when restoring a setup that needs them.

### Credentials and custom providers

An explicit `apiKey` always wins; a blank one is refused. Without it, the key
follows the endpoint:

- `console.nace.ai` and its legacy production alias `drex.nace.ai` (HTTPS, port
  443) use `NACE_API_KEY`.
- An endpoint set with `NACE_BASE_URL`, such as an on-prem deployment, also uses
  `NACE_API_KEY`:

  ```sh
  export NACE_API_KEY=... NACE_BASE_URL=https://nace.customer.example
  ```

  ```ts
  const classifier = new NaceClassifier();
  ```

- OpenRouter (`https://openrouter.ai/api/v1`) uses `OPENROUTER_API_KEY`, never
  `NACE_API_KEY`, even with `openrouter: false`.
- A custom `baseUrl` in code needs its own `apiKey`. To use `NACE_API_KEY` for a
  custom endpoint, set it with `NACE_BASE_URL` instead.

```ts
const classifier = new NaceClassifier({
  baseUrl: "https://openrouter.ai/api/v1",
  apiKey: process.env.OPENROUTER_API_KEY,
});
```

A base URL that contains a user name or password is refused; pass the key as
`apiKey`. Pass the same settings through `classifierOptions` when constructing a
router. Vercel bypass headers are stripped for custom destinations. Requests
refuse HTTP redirects; configure the final API URL directly. Serialized
classifiers keep the resolved destination and use `OPENROUTER_API_KEY` for
OpenRouter or `NACE_CUSTOM_API_KEY` for other custom hosts. A classifier
serialized for a custom endpoint refers to `NACE_CUSTOM_API_KEY`; pass that one
secret in `load`'s `secretsMap`.

Malformed probabilities, confidence values or score rubrics raise `NaceAPIResponseValidationError`. The default tool-gate error policy blocks the call.

## Errors

Every error extends LangChain's `LangChainError`. Check errors with `.isInstance()`, which keeps working when two copies of the package are installed. This package never adds your state, questions or keys to an error message. A message does include text from the provider's error response (for a 422, each issue's `path: message`), clipped to 500 characters, so if a provider repeats part of your request in its error, that text is in the message. The full response stays on `error.body` and every issue on `error.issues`; both are non-enumerable, so `console.log(error)` and `JSON.stringify(error)` don't print them. `error.type` is cut to 64 characters, and `error.requestId` is kept only when it is a short token.

| Error                                                     | When                                                 |
| --------------------------------------------------------- | ---------------------------------------------------- |
| `NaceAuthenticationError`                                 | 401                                                  |
| `NaceInsufficientCreditError`                             | 402, with the Billing link                           |
| `NaceUnprocessableEntityError`                            | 422; lists each issue's `path: message`              |
| `NaceRateLimitError`                                      | 429, after retries (`retryAfterMs`)                  |
| `NaceOverloadedError`                                     | 529, after retries                                   |
| `NaceAPIConnectionError`, `NaceAPITimeoutError`           | network problems                                     |
| `NaceImageModelError`, `NaceImageError`, `NaceMediaError` | images or media that can't be sent; nothing was sent |
| `NaceBatchStoppedError`                                   | a `batch` input that was never sent                  |
- **Retries:** 408, 429, 5xx and 529 responses are retried (`maxRetries: 2`), waiting as long as `retry-after-ms` asks. Each attempt may take up to 60 s.
- **Cancelling:** a call's `signal` or `timeout`, or a cancelled agent run, also aborts the HTTP request.
- **Batches:** `batch` is LangChain's own, with one addition: it stops sending. A 401, 402 or 403 stops the batch it happens in, and the batches nested in it. Another batch running at the same time stops at its own first 401, 402 or 403. No new input is sent after one, with or without `returnExceptions`, because the classifier's key or account can't be used and every later request would fail the same way. Without `returnExceptions`, no new input is sent once the batch has rejected. Requests already sent finish, including the SDK's own retries of them, and their results are discarded when the batch rejects. An input that was not sent fails with a `NaceBatchStoppedError` (its `cause` is the failure that stopped the batch) inside its own run, so your callbacks see it. A batch that an `invoke` override starts with `this.batch` runs inside the batch it came from: it stops when that batch stops, and a 401, 402 or 403 inside it stops that batch too. Batches started on their own stay independent. LangChain runs callback handlers on a shared queue, so a classifier call made from inside a callback handler can be refused with `NaceBatchStoppedError` while another batch on the same classifier is stopping; nothing is sent in that case. Limit: after any other failure, such as a 422, the batch stops when it rejects, a moment after the failure, so an input dispatched in between can still be sent: the next one in the queue, or one started while the failed input's error callbacks are still running. With `returnExceptions: true` such a failure stays with its own input and the rest are sent. A cancelled input fails alone. `maxConcurrency` comes from the call options, then `batchOptions`, then the constructor (default 8); an invalid value such as `NaN` is rejected, as on any Runnable. Each input goes through `invoke`, so a subclass that overrides `invoke` (to redact input, say) applies to every input, sent or not. An `invoke` override that recovers from an error keeps the batch going, except after a 401, 402 or 403, which always stop it.

## Tracing

Calls show up in LangSmith as `llm` runs (`ls_provider: "nace"`) with the questions, the full answers and probabilities, token usage and the Drex request id. The router and the middlewares add their thresholds to the run metadata.

## Development

```bash
pnpm install
pnpm lint && pnpm typecheck && pnpm test     # offline, against a fake Drex
NACE_API_KEY_LIVE=nace_sk_... pnpm test:int  # live contract tests
pnpm build && pnpm smoke                     # install the packed tarball in a fresh project
```

## License

[MIT](https://github.com/nace-ai/langchain-nace-js/blob/main/LICENSE)
