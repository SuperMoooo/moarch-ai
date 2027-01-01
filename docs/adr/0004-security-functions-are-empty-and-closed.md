# Security functions are empty and closed

An API key check, rate limits, guardrails and permissions are generated empty, like every other
function (0001). Shipping them working was the alternative: nobody would forget them, but the
owner would trust code they never read, in the part where reading matters most.

So they fail closed. The API endpoint depends on `require_api_key` and `limit_requests`, which
raise `NotImplementedError`, and no request gets through until both are written. Each project
with an API, an LLM or MCP gets a `SECURITY.md` that lists what can go wrong and names the file
for it.
