import { NextRequest } from 'next/server';

export const runtime = 'nodejs';
export const dynamic = 'force-dynamic';

function agentUrl(request: NextRequest, path: string[]) {
  const base = (process.env.AGENT_BASE_URL ?? process.env.NEXT_PUBLIC_AGENT_BASE_URL ?? 'http://127.0.0.1:8100').replace(/\/$/, '');
  const suffix = path.map((part) => encodeURIComponent(part)).join('/');
  return `${base}/${suffix}${request.nextUrl.search}`;
}

async function proxy(request: NextRequest, context: { params: { path: string[] } }) {
  try {
    const response = await fetch(agentUrl(request, context.params.path), {
      method: request.method,
      headers: request.method === 'GET' || request.method === 'HEAD'
        ? undefined
        : { 'content-type': request.headers.get('content-type') ?? 'application/json' },
      body: request.method === 'GET' || request.method === 'HEAD' ? undefined : await request.arrayBuffer(),
      // Keep SSE open and prevent caching health responses.
      cache: 'no-store',
    });
    if (context.params.path.join('/') === 'health' && request.method === 'GET' && !response.ok) {
      return Response.json({ ok: false, llm_reachable: false, detail: 'Agent service is offline' }, { status: 200 });
    }
    const headers = new Headers();
    const contentType = response.headers.get('content-type');
    if (contentType) headers.set('content-type', contentType);
    headers.set('cache-control', 'no-cache, no-transform');
    return new Response(response.body, { status: response.status, headers });
  } catch {
    // A health probe is expected to fail while the optional agent is stopped.
    // Keep it out of the server's 5xx log stream; the client reads `ok:false`
    // and presents the assistant as offline. Chat calls still return 502.
    if (context.params.path.join('/') === 'health' && request.method === 'GET') {
      return Response.json({ ok: false, llm_reachable: false, detail: 'Agent service is offline' }, { status: 200 });
    }
    return Response.json({ detail: 'Agent service is unreachable' }, { status: 502 });
  }
}

export const GET = proxy;
export const POST = proxy;
export const DELETE = proxy;
