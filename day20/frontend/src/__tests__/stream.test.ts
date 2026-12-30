import { describe, expect, it } from "vitest";
import {
  buildCitationChips,
  createFeedbackPayload,
  drainSSEBuffer,
  parseCitationString,
  parseSSEFrame,
} from "../lib/stream";

describe("SSE stream parsing", () => {
  it("parses a complete SSE frame with JSON data", () => {
    const parsed = parseSSEFrame('event: token\ndata: {"token":"Hello "}\n');
    expect(parsed).toEqual({
      event: "token",
      data: { token: "Hello " },
    });
  });

  it("ignores comments and invalid frames gracefully", () => {
    expect(parseSSEFrame(": keep-alive")).toBeNull();
    expect(parseSSEFrame("event: token\ndata: not-json")).toBeNull();
  });

  it("drains complete frames and keeps incomplete remainder", () => {
    const buffer =
      'event: start\ndata: {"message_id":"msg_1"}\n\n' +
      'event: token\ndata: {"token":"Hi"}\n\n' +
      'event: token\ndata: {"tok';

    const { events, remainder } = drainSSEBuffer(buffer);
    expect(events).toHaveLength(2);
    expect(events[0]).toEqual({ event: "start", data: { message_id: "msg_1" } });
    expect(events[1]).toEqual({ event: "token", data: { token: "Hi" } });
    expect(remainder).toBe('event: token\ndata: {"tok');
  });
});

describe("Citation chip utilities", () => {
  it("parses [source, page N] citations accurately", () => {
    expect(parseCitationString("[manual1.pdf.pdf, page 4]")).toEqual({
      source: "manual1.pdf.pdf",
      page: 4,
    });
  });

  it("builds deduplicated citation chips enriched with real source metadata", () => {
    const chips = buildCitationChips(
      ["[manual1.pdf.pdf, page 1]", "[manual1.pdf.pdf, page 1]"],
      [
        {
          source: "manual1.pdf.pdf",
          page: 1,
          chunk_id: 2,
          dense_score: 0.71,
          rerank_score: 3.5,
          excerpt: "Reviewed annually.",
        },
      ],
      true
    );

    expect(chips).toHaveLength(1);
    expect(chips[0].label).toBe("manual1.pdf · p. 1");
    expect(chips[0].chunk_id).toBe(2);
    expect(chips[0].excerpt).toBe("Reviewed annually.");
    expect(chips[0].verified).toBe(true);
  });

  it("handles empty citations cleanly without inventing sources", () => {
    expect(buildCitationChips([], [], true)).toEqual([]);
  });
});

describe("Feedback payload builder", () => {
  it("creates a valid feedback payload with trimmed text", () => {
    const payload = createFeedbackPayload({
      messageId: "msg_42",
      question: "  What is the review schedule?  ",
      answer: "Annually.",
      rating: "up",
      citations: ["[manual1.pdf.pdf, page 1]"],
    });

    expect(payload).toEqual({
      message_id: "msg_42",
      question: "What is the review schedule?",
      answer: "Annually.",
      rating: "up",
      citations: ["[manual1.pdf.pdf, page 1]"],
    });
  });
});
