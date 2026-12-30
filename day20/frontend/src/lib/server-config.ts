/**
 * Server-side configuration for Next.js API Route Handlers.
 * Keeps `BACKEND_API_KEY` strictly on the server so it is never leaked
 * into the client-side browser bundle.
 */
export function getBackendConfig() {
  const baseUrl = (
    process.env.BACKEND_API_URL ||
    process.env.NEXT_PUBLIC_API_URL ||
    "http://127.0.0.1:8000"
  ).replace(/\/+$/, "");

  const apiKey = (process.env.BACKEND_API_KEY || process.env.API_KEY || "").trim();

  return { baseUrl, apiKey };
}
