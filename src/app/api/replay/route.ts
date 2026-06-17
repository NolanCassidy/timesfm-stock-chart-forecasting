import { NextResponse } from "next/server";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const defaultBackendUrl = "http://127.0.0.1:8000";

function backendUrl() {
  return (process.env.TIMESFM_API_BASE_URL || defaultBackendUrl).replace(/\/$/, "");
}

export async function POST(request: Request) {
  const baseUrl = backendUrl();

  try {
    const body = await request.json();
    const upstream = await fetch(`${baseUrl}/api/replay`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
      },
      body: JSON.stringify(body),
      cache: "no-store",
    });

    const text = await upstream.text();

    return new Response(text, {
      status: upstream.status,
      headers: {
        "content-type": upstream.headers.get("content-type") || "application/json",
      },
    });
  } catch (error) {
    return NextResponse.json(
      {
        response_msg: `TimesFM backend is unavailable at ${baseUrl}.`,
        detail: error instanceof Error ? error.message : "Unknown replay proxy error",
      },
      { status: 502 },
    );
  }
}
