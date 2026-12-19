# Changelog

## 0.4.0 (2026-12-19)

- `NaceRerank`: a document compressor (`BaseDocumentCompressor`) for RAG. It asks Drex one yes/no question per passage ("Does this passage help answer the question?"), all in one `/v1/systemone` request (split into concurrent requests of 512 above that), and returns new `Document`s ordered by the probability of yes, with it as `metadata.relevanceScore`. Options: `topN`, `minProbability`, `instructions`, and the classifier's model, key and endpoint options. A response that doesn't answer every passage with a probability raises `NaceAPIResponseValidationError`. Works with `ContextualCompressionRetriever`; see the README and `examples/rerank.ts`.
- `NaceRerank` sends `User-Agent` and `X-Nace-Client: langchain-nace-js-rerank/<version>`, so Nace counts reranking apart from classification.

## 0.3.0

- The default model is `drex-latest`, Drex's alias for its newest model (`drex-max-v2` today). It was `drex-max`, an id Drex retired. Drex answered it with its replacement, so results don't change, but OpenRouter stopped serving `nace-ai/drex-max` on 2026-12-19. Pin `drex-max-v2` if you need results that never change.
- Images are no longer refused for `drex-v2.0` and `drex-v1.5`. Both ids are retired, and Drex answers them with `drex-max-v2`, which reads images. `isTextOnly()` and `NaceImageModelError` stay for any text-only model Drex ships later.
- The README's OpenRouter row names `nace-ai/drex-max-v2`, and it no longer says `drex-latest` is `drex-max-v1.2`. Error messages suggest `model: "drex-latest"`.
- The live tests use `drex-latest` and `drex-max-v2`, and OpenRouter's `nace-ai/drex-max-v2`.

## 0.2.0

- NDI (Nace Document Intelligence): `NaceDocumentLoader` (parse a URL, local file or bytes into Markdown `Document`s, whole or chunked by page or section), `NaceExtractTool` (extract JSON-Schema fields from a document, with each field's status, confidence and quoted source text) and `NaceSearchTool` (answer a question over an ingested workspace, with the answer, its confidence and its evidence). The three components share the classifier's credential rules (never OpenRouter), delete the job they create and the file they upload after the read, and are server-side only.
- NDI review fixes: an error message that echoes the API key or repeats a signed source URL is scrubbed on the raised error and its whole cause chain, and the loader's `source` metadata keeps a URL without its query; the configured `timeout` bounds the whole job, so a poll or a content download that outlasts it fails with `NaceAPITimeoutError` instead of returning late or hanging (the deadline is best-effort: a request in flight, an SDK retry or the clean-up delete can still run slightly past it); a create that ends in `503 job_pending` raises an error that carries the request's `idempotencyKey`, so a retry resumes the job instead of starting a second one; a parse asked for `text` returns that text instead of an empty document, and a result with neither markdown nor text fails loudly; a search whose agent ran out of steps reports `exhausted: true` in the tool's content, because that answer is partial.
- NDI second review: the loader's enumerable `source` field keeps a URL without its query too (the request still sends the full URL from a private field, so serializing the loader leaks no signature); a truncated `text`-only parse keeps its preview and logs one `console.warn` instead of replacing it with the Markdown the download link carries; the job's deadline is now an `AbortSignal` on the create and the polls as well, so a request in flight is aborted at the configured `timeout` and no poll starts after it — best-effort, like every deadline here; and the README documents that a `503 job_pending` job is resumed only through `nace-sdk` with the error's `idempotencyKey` — a re-invoked tool mints a fresh key and starts a second job.
- NDI third review: `parseKwargs` — which can hold a PDF's `password` — became a non-enumerable property of the loader, so `JSON.stringify` and `util.inspect` of a loader never show it (`loader.parseKwargs` still reads it, and the parse request still carries it); signed-URL redaction now parses with the URL class and drops the query, the fragment, the user name and the password, so a signed URL with spaces in its path is redacted too (and shown percent-encoded); and the job `timeout` is documented as best-effort: a request in flight, an SDK retry or the clean-up delete can run slightly past the deadline.

## 0.1.1

- Published as `@nace-ai/langchain-nace`; the unscoped `langchain-nace` package is deprecated.

- Save each tool-gate decision in the agent's checkpoint (a `NaceGateDecision` task) and replay it on resume, on any worker, without asking Drex again. A pending approval no longer survives a change in the call, its context or the policy, and a lower-risk recheck can no longer bypass a pending rejection, including for custom decisions. Editing the paused state or resuming an earlier checkpoint makes the gate check the call again as a new call, and an answer that is already waiting blocks it instead of applying to a new decision. A custom `GateDecision` needs an `id` to be resumed after a pause. Screenshots are captured inside that task on a first run, so a failing screenshot source is a failed check like any other. With `onError: "throw"`, a failed check fails the run and retrying the run checks again; in runs with a `thread_id`, an outer middleware can't catch it and continue (without one, or outside a LangGraph run, the gate decides directly, and its error is an ordinary error). With `onError: "block"`, the block is saved and replayed. A resumed call whose screenshots can't be captured again is blocked. Put the gate before retry middleware, and don't call LangGraph tasks or interrupts from a `screenshots` function.
- Test the oldest supported `@langchain/core`, `@langchain/langgraph` and `langchain` releases with a single copy of each.
- Exclude custom headers from inspection and serialization while preserving outgoing request headers.
- Reject out-of-range probabilities, confidences and scores, and invalid score rubrics.
- Preserve special answer IDs in typed response accessors.
- batch: use LangChain's own `batch` with a stop check at the request. A 401, 402 or 403 stops the batch it happens in, and the batches nested in it. Another batch running at the same time stops at its own first 401, 402 or 403. No new input is sent after one, with or without `returnExceptions`, because the classifier's key or account can't be used; after any other failure, none is sent once the batch has rejected (an input dispatched in the moment between a failure and the rejection, or while the failed input's error callbacks run, can still go out). Requests already sent finish, including the SDK's own retries, and their results are discarded when the batch rejects. An input that was not sent fails with a `NaceBatchStoppedError` in its own callback run. Every input goes through `invoke`, so an overridden `invoke` applies to sent and unsent inputs alike. An `invoke` override that recovers from an error keeps the batch going, except after a 401, 402 or 403, which always stop it. A batch an override starts with `this.batch` runs inside the batch it came from: it stops with it, and a 401, 402 or 403 inside it stops that batch too. A cancelled input fails alone. `maxConcurrency` comes from the call options, then `batchOptions`, then the constructor; an invalid value such as `NaN` is rejected, as on any Runnable.
- Require explicit provider keys outside the production Nace HTTPS hosts; reject blank keys.
- Pin the resolved destination in serialization and use provider-specific secret references.
- Strip Vercel bypass headers for custom hosts and refuse HTTP redirects.
- Match OpenRouter by exact hostname, including its DNS trailing-dot form.
- Document Drex Max's current limit of 512 questions per request.
- Restore NACE_BASE_URL with NACE_API_KEY for on-prem and other custom endpoints; OpenRouter reads OPENROUTER_API_KEY and never the Nace key; reject credentials in base URLs.
- Withdraw 0.1.0 from npm.
- Credit @langchain/typesafe (MIT) in THIRD_PARTY_NOTICES.md.
- Document upgrading from 0.1.0 and replacing credentials used with custom providers.
- Refuse a response that doesn't answer the questions asked: a missing answer, an answer of another type, a choice that was not offered, or a score legend of a different length than the rubric. Extra answers and unknown question types are still accepted. The error names the question (quoted, at most 64 characters) and never repeats text from the response.
- Read the tool gate's risk against the rubric that was asked: an answer with a legend of another length is blocked as unchecked, not scaled by its own legend (a 100-level legend turned "Severe" into 0.04 and allowed the call).
- `naceConditionalEdge` refuses an answer that is not one of the question's labels, so a label such as `__end__` can no longer pick the next node.
- Keep API error messages short: an HTML error page from a gateway becomes one line, other text is cut to 500 characters, and the billing link and request id are added after the cut. This package never adds the caller's state, questions or keys to an error message. Text from the provider's error response is included, clipped to 500 characters, and the full response stays on the error's non-enumerable `body`. The error's `cause` is a one-line summary instead of the SDK's error, so printing an error no longer prints the whole response. `issues` is non-enumerable too (still read as `error.issues`), so a long issue no longer shows in `console.log(error)` or `JSON.stringify(error)`. The error `type` is cut to 64 characters, and a `requestId` that is not a short token (letters, digits, `.`, `_`, `:`, `-`; at most 128) is dropped.
- A 402 from OpenRouter points to OpenRouter's credits page (`OPENROUTER_CREDITS_URL`) instead of the Drex billing page.
- Refuse `modelKwargs` that set `model`, `state`, `questions` or `images`: `images` used to reach a text-only model and skip its refusal.

## 0.1.0

First release. Withdrawn from npm; use 0.1.1 or later.

Before release, a review found and fixed: an API key printed by `console.log(router)`; the tool gate reusing a cached verdict for a different call with the same tool call id; OpenAI `input_image`, Anthropic `source` and Google `media` image blocks sent as text; cancellation and `timeout` not aborting the HTTP request; an unsendable screenshot blocking every later call; `__proto__` keys dropped; noul criteria with unknown keys dropped silently.

- `NaceClassifier`: a Runnable that asks Drex typed questions (`noul`, `choice`, `score`) about text, JSON, LangChain messages and images, and returns full probabilities, usage and the request id. Default model `drex-max`.
- Images on Drex Max from bytes, paths, base64, data URLs, LangChain image blocks and `nace-sdk` uploads; images inside messages (objects or `{ role, content }`) are moved to `images` as "Image N".
- `NaceRouter` with `.branch()`, and `naceConditionalEdge` for LangGraph with a `human_review` fallback.
- `@nace-ai/langchain-nace/middleware`: `naceAutoModeMiddleware` (tool gate: risk, destructive, asked-for; block, ask a person, or allow; fails closed) and `naceModelRouterMiddleware` (one Drex choice per run; escalates when unsure or on errors).
- Drop-in for `@langchain/typesafe`: same question objects, options, response fields, and middleware names (`autoModeMiddleware`, `modelRouterMiddleware`).
- OpenRouter backend; attribution headers `User-Agent` and `X-Nace-Client: langchain-nace-js/<version>`.
