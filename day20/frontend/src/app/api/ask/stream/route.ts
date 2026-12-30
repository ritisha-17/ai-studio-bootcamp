import { NextRequest, NextResponse } from "next/server";
import { getBackendConfig } from "@/lib/server-config";

export const dynamic = "force-dynamic";

export async function POST(req: NextRequest) {
  const { baseUrl, apiKey } = getBackendConfig();

  if (!apiKey) {
    return NextResponse.json(
      {
        detail:
          "Server proxy is missing BACKEND_API_KEY. Set it in day20/frontend/.env.local.",
      },
      { status: 500 }
    );
  }

  let body: { question?: string };
  try {
    body = await req.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON request body." }, { status: 400 });
  }

  const question = typeof body.question === "string" ? body.question.trim() : "";
  if (!question) {
    return NextResponse.json(
      { detail: "Question must not be empty." },
      { status: 422 }
    );
  }

  try {
    const upstream = await fetch(`${baseUrl}/ask/stream`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
        "X-API-Key": apiKey,
      },
      body: JSON.stringify({ question, stream: true }),
      cache: "no-store",
      signal: req.signal,
    });

    if (!upstream.ok || !upstream.body) {
      let detail = `Backend returned HTTP ${upstream.status}.`;
      try {
        const errJson = await upstream.json();
        if (errJson?.detail) {
          detail = String(errJson.detail);
        }
      } catch {
        // Keep fallback status detail.
      }
      return NextResponse.json({ detail }, { status: upstream.status || 502 });
    }

    return new Response(upstream.body, {
      status: 200,
      headers: {
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        Connection: "keep-alive",
        "X-Accel-Buffering": "no",
      },
    });
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      return new Response(null, { status: 499 });
    }
    return NextResponse.json(
      {
        detail: `Unable to reach the RAG backend at ${baseUrl}. Ensure the FastAPI server is running.`,
      },
      { status: 503 }
    );
  }
}
