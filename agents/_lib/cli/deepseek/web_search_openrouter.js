/* ssd patch_dsh.py: web search through OpenRouter's chat completions and its web plugin (web_search_openrouter.js).
 * OpenRouter runs the search for its Messages endpoint too but returns no web_search_tool_result blocks there, which this
 * provider requires; chat completions returns the results as url_citation annotations. Each search is one line of
 * $AGENT_LOGS/web-searches.jsonl, and past AGENT_CONFIG's web_search_max (400 by default) a search is refused. */
const SSD_SEARCH_LOG = "web-searches.jsonl";
const SSD_SEARCH_MAX_DEFAULT = 400;
const SSD_SNIPPET_CHARS = 2000;
let ssdSearchesInFlight = 0;
let ssdSearchesUnlogged = 0;
function ssdSearchBudget() {
	try {
		const max = JSON.parse(process.env.AGENT_CONFIG || "{}").web_search_max;
		if (max !== void 0 && max !== null && max !== "" && Number.isFinite(Number(max)) && Number(max) >= 0) return Math.floor(Number(max));
	} catch {}
	return SSD_SEARCH_MAX_DEFAULT;
}
function ssdSearchLogPath(path) {
	const dir = process.env.AGENT_LOGS;
	return dir === void 0 || dir.length === 0 ? void 0 : path.join(dir, SSD_SEARCH_LOG);
}
/** Searches this run has already sent: the log's lines that were not refused, or this process's count without a log. */
function ssdSearchesSpent(fs, file) {
	if (file === void 0) return ssdSearchesUnlogged;
	let text;
	try {
		text = fs.readFileSync(file, "utf8");
	} catch {
		return 0;
	}
	let spent = 0;
	for (const line of text.split("\n")) {
		if (line.trim().length === 0) continue;
		try {
			if (JSON.parse(line).refused !== true) spent++;
		} catch {
			spent++;
		}
	}
	return spent;
}
function ssdSearchLog(fs, file, entry) {
	if (file === void 0) return;
	try {
		fs.appendFileSync(file, JSON.stringify({ time: new Date().toISOString(), ...entry }) + "\n");
	} catch {}
}
function ssdSnippet(text) {
	const trimmed = String(text ?? "").trim();
	return trimmed.length > SSD_SNIPPET_CHARS ? `${trimmed.slice(0, SSD_SNIPPET_CHARS)}…` : trimmed;
}
/** Map a chat-completions body to the provider's result: url_citation annotations are the sources, the text the answer. */
function ssdMapOpenRouterResponse(response) {
	const message = response?.choices?.[0]?.message ?? {};
	const seen = /* @__PURE__ */ new Set();
	const sources = [];
	for (const note of message.annotations ?? []) {
		const cite = note?.type === "url_citation" ? note.url_citation ?? note : void 0;
		const url = typeof cite?.url === "string" ? cite.url : "";
		if (url.length === 0 || seen.has(url)) continue;
		seen.add(url);
		const snippet = ssdSnippet(cite.content);
		sources.push({
			url,
			...typeof cite.title === "string" && cite.title.length > 0 ? { title: cite.title } : {},
			...snippet.length > 0 ? { snippet } : {}
		});
	}
	if (sources.length === 0) throw new WebError("OpenRouter returned no url_citation annotations; the request may not have triggered its web plugin", "WEB_PROVIDER_ERROR");
	const content = typeof message.content === "string" ? message.content.trim() : "";
	return {
		...content.length > 0 ? { content } : {},
		sources,
		truncated: false
	};
}
async function ssdOpenRouterSearch(provider, options, request, signal) {
	const fs = await import("node:fs");
	const path = await import("node:path");
	const file = ssdSearchLogPath(path);
	const budget = ssdSearchBudget();
	const query = String(request.query ?? "");
	if (ssdSearchesSpent(fs, file) + ssdSearchesInFlight >= budget) {
		ssdSearchLog(fs, file, { query, sources: 0, ok: false, refused: true, error: "budget spent" });
		throw new WebError(`This run's web search budget is spent: ${budget} searches (web_search_max). No search was made. Use web_fetch for a known URL, prsearch for pull requests, or refs for the projects' code.`, "WEB_SEARCH_BUDGET_SPENT");
	}
	ssdSearchesInFlight++;
	const started = Date.now();
	let sent = false;
	let cost;
	try {
		const endpoint = `${options.baseURL}/chat/completions`;
		const apiKey = await provider.apiKey(options, signal);
		throwIfSearchAborted(signal);
		const results = Number.isInteger(request.maxResults) && request.maxResults > 0 ? request.maxResults : 5;
		const body = {
			model: options.model,
			max_tokens: options.maxTokens,
			messages: [{
				role: "user",
				content: `Search the web for: ${query}\n\nAnswer in at most three sentences from the search results, citing them.`
			}],
			plugins: [{
				id: "web",
				max_results: results
			}],
			reasoning: { enabled: false },
			usage: { include: true }
		};
		options.recordRequest?.({ endpoint, body });
		let response;
		sent = true;
		try {
			response = await fetch(endpoint, {
				method: "POST",
				redirect: "error",
				headers: {
					"authorization": `Bearer ${apiKey}`,
					"content-type": "application/json",
					"accept": "application/json",
					"user-agent": USER_AGENT
				},
				body: JSON.stringify(body),
				...signal !== void 0 ? { signal } : {}
			});
		} catch (error) {
			if (signal?.aborted === true || isAbortError(error)) throw searchAborted(signal, error);
			throw new WebError(`OpenRouter search request failed: ${String(error)}`, "WEB_PROVIDER_ERROR", { cause: error });
		}
		if (!response.ok) {
			let message = `OpenRouter API error (HTTP ${response.status})`;
			try {
				const parsed = await response.json();
				const detail = typeof parsed.error === "string" ? parsed.error : parsed.error?.message ?? parsed.message;
				if (detail !== void 0 && detail.length > 0) message += `: ${detail}`;
			} catch (error) {
				if (signal?.aborted === true || isAbortError(error)) throw searchAborted(signal, error);
			}
			throw new WebError(message, "WEB_PROVIDER_ERROR");
		}
		let parsed;
		try {
			parsed = await response.json();
		} catch (error) {
			if (signal?.aborted === true || isAbortError(error)) throw searchAborted(signal, error);
			throw new WebError(`OpenRouter returned an unprocessable response body: ${String(error)}`, "WEB_PROVIDER_ERROR", { cause: error });
		}
		if (typeof parsed?.usage?.cost === "number") cost = parsed.usage.cost;
		const result = ssdMapOpenRouterResponse(parsed);
		ssdSearchLog(fs, file, { query, sources: result.sources.length, ok: true, ms: Date.now() - started, ...cost !== void 0 ? { cost } : {} });
		return result;
	} catch (error) {
		if (sent) ssdSearchLog(fs, file, { query, sources: 0, ok: false, ms: Date.now() - started, error: String(error?.message ?? error).slice(0, 300), ...cost !== void 0 ? { cost } : {} });
		throw error;
	} finally {
		ssdSearchesInFlight--;
		if (sent && file === void 0) ssdSearchesUnlogged++;
	}
}
