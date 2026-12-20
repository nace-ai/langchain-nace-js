# @nace-ai/langchain-nace (JS) design

The JavaScript/TypeScript counterpart of the Python [`langchain-nace`](https://pypi.org/project/langchain-nace/): same behaviour and wire format, in LangChain.js's shape. API compatibility with `@langchain/typesafe` is a requirement: switching is an import change.

## Principles

- **No model enum.** Any model id is sent exactly as given, so new Drex releases work without a package release. The code holds no model facts: Drex retired its text-only models and answers their ids with an image-capable model, so `TEXT_ONLY_MODELS` is empty and images are never refused before sending.
- **Drex is the authority on limits.** Question counts, sizes and image rules are enforced by the server; its 422 is shown with each issue's `path: message`.
- **Forward compatible.** Unknown question types, unknown answer types (`RawAnswer`), new response fields (`raw`) and new request fields (`modelKwargs`) pass through.
- **Never drop data silently.** The classifier throws on images or media it can't send. Middleware replaces unreadable media with placeholders, so a photo in the chat doesn't stop an agent.
- **Fail safe.** The tool gate blocks when Drex can't be reached; the model router escalates to the strongest model.
- **Drop-in for `@langchain/typesafe`.** Same question objects, constructor options, response fields, middleware names and options; anything TypeSafe accepts, this package accepts with the same meaning. Intentional differences are listed in the README.

## System design

```mermaid
flowchart TB
    APP["Your code: LCEL / LangGraph / createAgent"]
    subgraph Pkg["@nace-ai/langchain-nace"]
        NC["NaceClassifier (Runnable: invoke / batch)"]
        NR["NaceRouter .branch()"]
        NE["naceConditionalEdge (LangGraph path)"]
        MR["naceModelRouterMiddleware<br/>beforeAgent + wrapModelCall"]
        AM["naceAutoModeMiddleware<br/>wrapToolCall"]
        GATE["GateQuestions → GateVerdict → GatePolicy → Allow / AskHuman / Block"]
        CORE["Core: encodeState (messages → JSON, lift images) · toDrexImage · toWire (instructions always a string) · OpenRouter shaping · parseResponse (keeps unknown answers) · convertError (Nace* errors)"]
    end
    subgraph SDK["nace-sdk"]
        CL["NaceClient: retries 408/429/5xx/529 with retry-after-ms, 60 s per attempt, no total retry budget"]
        FX["fetch wrapper: User-Agent = @nace-ai/langchain-nace/version<br/>clientInfo: X-Nace-Client"]
    end
    NACE["console.nace.ai/v1/systemone"]
    ORT["openrouter.ai/api/v1/systemone"]
    LS[("LangSmith: llm runs with answers, probabilities, usage, request id, thresholds")]
    APP --> NC & NR & NE & MR & AM
    NR --> NC
    NE --> NC
    MR --> NC
    AM --> GATE --> NC
    NC --> CORE
    NC --> CL --> FX --> NACE & ORT
    NC -. traces .-> LS
```

`nace-sdk` sets its own `User-Agent` after merging caller headers, so the attribution `User-Agent` is set by a `fetch` wrapper handed to the SDK. The SDK's default 30 s total retry budget would skip the retry after a slow failed attempt (Drex may take 55 s), so it is turned off: `timeout` bounds each attempt and `maxRetries` their number.

## Tool gate (per tool call)

```mermaid
flowchart LR
    TC["Agent proposes tool call"] --> G{"gated?"}
    G -- no --> RUN["run tool"]
    G -- yes --> CTX["original_request (1st user message, always) + latest user message + last 20 messages + tool call + description + screenshots (Drex Max)"]
    CTX --> Q["ONE Drex request: risk Score · destructive Noul · matches_request Noul"]
    Q -- "400/413/422 with images" --> Q2["retry once without images"] --> V
    Q --> V["GateVerdict (risk = score / top level)"]
    Q -- "Drex unreachable" --> B
    V --> P{"thresholdPolicy"}
    P -- "risk ≥ 0.75, or destructive and not asked for" --> B["Block: error ToolMessage"]
    P -- "risk ≥ 0.4, or destructive" --> A["AskHuman: interrupt() → approve / edit / reject"]
    P -- otherwise --> RUN
    A -- "approve / edit" --> RUN
    A -- reject --> B
    A -- "no checkpointer" --> B
```

Resuming after an interrupt re-runs the hook. The decision is saved in the checkpoint as a LangGraph task, so the resume replays it on any worker: the person answers the question they were asked, and Drex isn't called twice. A changed context or policy blocks the call instead, and so does an answer that is already waiting when the gate has to decide again (after a state edit or a resume from an earlier checkpoint); a custom decision needs an `id` to be resumed. The call's input, screenshots included, is captured inside that task on a first run, so a failing screenshot source is a failed check like any other. A check that fails with `onError: "throw"` fails the run and is not recorded, so a retry captures and asks again; in runs with a `thread_id`, LangGraph doesn't let an outer middleware catch that error and continue, while without one (or outside a LangGraph run) the gate decides directly and its error is an ordinary error that outer middleware may catch. With `onError: "block"` the failure is saved and replays as the same block. On a replay the current input is captured only to compare it with the saved digest, and a call whose input can't be captured again is blocked. Replay depends on LangGraph's rule that a node calls tasks and interrupts in the same order on every run, so the gate goes before retry middleware (a retry around it can resume an earlier decision when the tool fails only sometimes), and screenshot sources must not call `task()` or `interrupt()`.

## Data model

| Type                                                        | Fields                                                                                                                                                      |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Noul`                                                      | `type: "noul"`, `instructions?`, `criteria?: { true?, false? }`                                                                                             |
| `Choice`                                                    | `type: "choice"`, `criteria: { label: description \| null }`, `instructions?`                                                                               |
| `Score`                                                     | `type: "score"`, `criteria: level[]` (low → high), `instructions?`                                                                                          |
| `ClassificationResponse`                                    | `model`, `answers`, `usage { inputTokens, outputTokens, imageTokens }`, `requestId`, `evaluationTimeMs`; non-enumerable `raw`, `nouls`, `choices`, `scores` |
| `NoulAnswer` / `ChoiceAnswer` / `ScoreAnswer` / `RawAnswer` | `noul` / `choice, probabilities, confidence` / `score, legend, probabilities, confidence` / `type` + any fields                                             |
| `RouteDecision`                                             | `route`, `answer: ChoiceAnswer`, `fellBack`                                                                                                                 |
| `NaceModelRoute` (agent state `modelRoute`)                 | `route`, `choice`, `confidence`, `probabilities`, `escalated`, `reason: confident \| low_confidence \| error`                                               |
| `GateVerdict`                                               | `risk` (0..1), `pDestructive`, `pMatchesRequest`, `response`                                                                                                |

## Wire format (what reaches Drex)

| Field            | Sent as                                                                                                             |
| ---------------- | ------------------------------------------------------------------------------------------------------------------- |
| `model`          | exactly as given (default `drex-latest`, Drex's alias for its newest model)                                         |
| `state`          | string or JSON; messages as `{ role, content, tool_calls?, tool_call_id? }`; images replaced by `"[Image N]"`       |
| `questions.<id>` | `{ type, instructions: string, criteria }`; JSON instructions and criteria become JSON text                         |
| `images`         | base64 / data URL / `{ type: "workspace_file", ... }`; explicit images first, then images from messages             |
| OpenRouter       | no `images`; `state` = `[{ type: "text" }, { type: "image_url", image_url: { url: "data:..." } }, ...]`             |
| headers          | `User-Agent`, `X-Nace-Client` = `langchain-nace-js/<version>`; OpenRouter also `HTTP-Referer`, `X-OpenRouter-Title` |

`NaceRerank` sends `langchain-nace-js-rerank/<version>` instead, so Nace counts reranking on its own (Drex maps both names to the `langchain` channel).

## Reranker

`NaceRerank` is a `BaseDocumentCompressor` over an internal `NaceClassifier` subclass whose changes are its client name (the protected `clientName` getter) and the stop-on-any-failure check below, so it shares the classifier's credentials, transport, retries, error mapping and answer checks. One request per query: `state = { question: query }` and one `noul` question per passage, `p0`, `p1`, ..., each with the instructions followed by `\n\nPassage:\n` and the passage. A request closes when the next passage would take it past 512 passages (Drex's per-request limit) or 600,000 UTF-8 bytes of question instructions (`chunkPassages`, greedy and in order; Drex also caps a whole request at 262,144 tokens on drex-max-v2 and at 4 MiB). A passage over the byte budget on its own goes alone in its own request, untruncated. The requests go through the classifier's own `batch` (run name `NaceRerank`, at most `maxConcurrency`, default 8, in flight). That `batch` stops at once only after a 401, 402 or 403, so the internal subclass also overrides `classify`: the first failure of any kind marks the call failed, aborts the requests in flight through a shared `AbortSignal`, and refuses unsent requests with `NaceBatchStoppedError`; `compressDocuments` rejects with that first failure. A missing `pageContent` is read as `""`, as `Document` does. Documents come back as new `Document`s, sorted by probability (stable, so ties keep the retriever's order), filtered by `minProbability`, cut to `topN`, with `metadata.relevanceScore`. Each passage gets its own probability of helping answer the query, so a threshold can keep five passages, one, or none. The other passages in the request and their order can shift a score slightly, so choose the threshold on representative queries and pin the model (for example `drex-max-v2`) if you rely on it.

## NDI components

`NaceDocumentLoader` is a `BaseDocumentLoader` that turns one file (an https URL, a local path, or bytes) into `Document`s with NDI Parse: one document for the whole content (the Markdown, or the plain text when the output formats ask for `text` — a truncated `text`-only result keeps its preview, because the download link carries Markdown), or one per page or section chunk, with `source`, `job_id`, `page_count` and `chunk_id` in the metadata (`source` and the loader's own `source` field keep a URL without its query, user name and password — those parts of a signed link are credentials; only the request carries the URL exactly as given, from a private field, and `parseKwargs`, which can hold a PDF's `password`, is non-enumerable), and `page` only when the chunk has a page number. `NaceExtractTool` and `NaceSearchTool` are `StructuredTool`s with `responseFormat: "content_and_artifact"`: the content is a JSON string (extracted `data` and each field's `status`, `confidence` and `quotes`; the search `answer`, its `confidence`, its `evidences` and `exhausted`, which is `true` when the agent ran out of steps and the answer is partial) and the artifact is the raw NDI result. All three go through one internal `NdiClient`, which resolves credentials exactly like the classifier (never OpenRouter), uploads bytes with an upload token under a one-off path, creates the job, waits for it, and deletes the job and any uploaded file after the read — also after an error or a timeout. The configured `timeout` bounds the whole job: the create and the polls run under a signal that aborts at the deadline, the content download is cut at the same deadline, and a late result still fails with `NaceAPITimeoutError` — best-effort, like every deadline: a request in flight, an SDK retry or the clean-up delete can still run slightly past it. A create that ends in `503 job_pending` carries the request's `idempotencyKey` on the raised error; a tool re-invocation mints a fresh key, so resuming that job needs `nace-sdk` with the key from the error. A failed clean-up logs one `console.warn` line instead of failing the call. There is no retriever: automatic search returns one generated answer and the quotes it cites, so a tool gives the agent the answer and the evidence together.
