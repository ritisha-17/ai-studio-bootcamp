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

  let payload: unknown;
  try {
    payload = await req.json();
  } catch {
    return NextResponse.json({ detail: "Invalid JSON request body." }, { status: 400 });
  }

  try {
    const upstream = await fetch(`${baseUrl}/feedback`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": apiKey,
      },
      body: JSON.stringify(payload),
      cache: "no-store",
    });

    const data = await upstream.json().catch(() => ({
      detail: `Backend returned HTTP ${upstream.status}.`,
    }));

    return NextResponse.json(data, { status: upstream.status });
  } catch {
    return NextResponse.json(
      {
        detail: `Unable to reach the feedback API at ${baseUrl}.`,
      },
      { status: 503 }
    );
  }
}
