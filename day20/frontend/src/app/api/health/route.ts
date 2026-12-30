import { NextResponse } from "next/server";
import { getBackendConfig } from "@/lib/server-config";

export const dynamic = "force-dynamic";

export async function GET() {
  const { baseUrl } = getBackendConfig();

  try {
    const res = await fetch(`${baseUrl}/health`, {
      cache: "no-store",
      signal: AbortSignal.timeout(4000),
    });

    if (!res.ok) {
      return NextResponse.json(
        { status: "degraded", detail: `Backend returned HTTP ${res.status}.` },
        { status: res.status }
      );
    }

    const data = await res.json();
    return NextResponse.json(data, { status: 200 });
  } catch {
    return NextResponse.json(
      {
        status: "offline",
        detail: `Cannot reach FastAPI backend at ${baseUrl}. Make sure it is running.`,
      },
      { status: 503 }
    );
  }
}
