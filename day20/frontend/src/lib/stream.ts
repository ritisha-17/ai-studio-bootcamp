import type { CitationChipItem, ParsedSSEEvent, SourceChunk } from "./types";

/**
 * Parse a single Server-Sent Events (SSE) frame into `{ event, data }`.
 * Returns null if the frame is empty, a comment, or contains invalid JSON.
 */
export function parseSSEFrame(frame: string): ParsedSSEEvent | null {
  const lines = frame.split(/\r?\n/);
  let eventName = "message";
  const dataLines: string[] = [];

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    if (!line || line.startsWith(":")) {
      continue;
    }
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }

  if (dataLines.length === 0) {
    return null;
  }

  try {
    const parsed = JSON.parse(dataLines.join("\n"));
    if (parsed && typeof parsed === "object") {
      return { event: eventName, data: parsed as Record<string, unknown> };
    }
    return null;
  } catch {
    return null;
  }
}

/**
 * Consume complete SSE frames from a text buffer, returning parsed events
 * and any remaining incomplete trailing buffer.
 */
export function drainSSEBuffer(buffer: string): {
  events: ParsedSSEEvent[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n");
  const parts = normalized.split("\n\n");
  const remainder = parts.pop() ?? "";
  const events: ParsedSSEEvent[] = [];

  for (const part of parts) {
    const parsed = parseSSEFrame(part);
    if (parsed) {
      events.push(parsed);
    }
  }

  return { events, remainder };
}

/**
 * Parse inline citation strings such as `[manual1.pdf.pdf, page 1]` into
 * structured `{ source, page }` metadata without inventing missing fields.
 */
export function parseCitationString(raw: string): {
  source: string;
  page: number | null;
} {
  const trimmed = raw.trim().replace(/^\[/, "").replace(/\]$/, "").trim();
  const pageMatch = trimmed.match(/^(.*?)(?:,\s*(?:page|p\.?)\s*(\d+))$/i);

  if (pageMatch) {
    const source = pageMatch[1].trim() || trimmed;
    const pageNum = Number.parseInt(pageMatch[2], 10);
    return {
      source,
      page: Number.isFinite(pageNum) ? pageNum : null,
    };
  }

  return { source: trimmed || raw, page: null };
}

/**
 * Display-friendly filename (e.g., cleans duplicated `.pdf.pdf` only visually
 * while keeping the original backend `source` intact in details).
 */
export function formatSourceDisplayName(source: string): string {
  return source.replace(/\.pdf\.pdf$/i, ".pdf");
}

/**
 * Build deduplicated clickable citation chips from backend `citations` and
 * `sources`. Never fabricates citations or excerpts.
 */
export function buildCitationChips(
  citations: string[] = [],
  sources: SourceChunk[] = [],
  citationsVerified = true
): CitationChipItem[] {
  const sourceLookup = new Map<string, SourceChunk>();
  for (const src of sources) {
    const key = `${src.source}::${src.page}`;
    if (!sourceLookup.has(key)) {
      sourceLookup.set(key, src);
    }
  }

  const seen = new Set<string>();
  const chips: CitationChipItem[] = [];

  for (const raw of citations) {
    const { source, page } = parseCitationString(raw);
    const dedupKey = `${source}::${page ?? "na"}`;
    if (seen.has(dedupKey)) {
      continue;
    }
    seen.add(dedupKey);

    const matched = page !== null ? sourceLookup.get(`${source}::${page}`) : undefined;
    const shortName = formatSourceDisplayName(source);
    const label = page !== null ? `${shortName} · p. ${page}` : shortName;

    chips.push({
      id: dedupKey,
      label,
      source,
      page,
      raw,
      verified: citationsVerified,
      chunk_id: matched?.chunk_id ?? null,
      dense_score: matched?.dense_score ?? null,
      rerank_score: matched?.rerank_score ?? null,
      excerpt: matched?.excerpt ?? null,
    });
  }

  return chips;
}

/**
 * Build the feedback request payload sent to `/api/feedback`.
 */
export function createFeedbackPayload(params: {
  messageId: string;
  question: string;
  answer: string;
  rating: "up" | "down";
  citations?: string[];
  comment?: string;
}) {
  return {
    message_id: params.messageId,
    question: params.question.trim(),
    answer: params.answer,
    rating: params.rating,
    citations: params.citations ?? [],
    ...(params.comment?.trim() ? { comment: params.comment.trim() } : {}),
  };
}
