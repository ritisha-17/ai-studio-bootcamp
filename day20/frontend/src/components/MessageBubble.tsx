"use client";

import {
  AlertTriangle,
  Check,
  FileText,
  ShieldBan,
  Sparkles,
  ThumbsDown,
  ThumbsUp,
  User,
} from "lucide-react";
import { buildCitationChips } from "@/lib/stream";
import type { ChatMessage, CitationChipItem, FeedbackRating } from "@/lib/types";

interface MessageBubbleProps {
  message: ChatMessage;
  onSelectCitation: (citation: CitationChipItem) => void;
  onFeedback: (message: ChatMessage, rating: FeedbackRating) => void;
}

/**
 * Safely renders assistant text with readable bullet points, bold spans,
 * and subtle styling for inline `[source, page]` citation tags.
 */
function renderFormattedText(content: string, isStreaming?: boolean) {
  const lines = content.split("\n");

  const renderInline = (line: string, lineKey: string) => {
    const parts = line.split(/(\[[^\[\]]+?,\s*(?:page|p\.?)\s*\d+\]|\*\*[^*]+\*\*)/gi);
    return parts.map((part, idx) => {
      if (/^\[[^\[\]]+?,\s*(?:page|p\.?)\s*\d+\]$/i.test(part)) {
        return (
          <span
            key={`${lineKey}-${idx}`}
            className="mx-0.5 inline-block rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-medium text-indigo-700"
          >
            {part.replace(/^\[|\]$/g, "")}
          </span>
        );
      }
      if (/^\*\*[^*]+\*\*$/.test(part)) {
        return (
          <strong key={`${lineKey}-${idx}`} className="font-semibold text-slate-900">
            {part.slice(2, -2)}
          </strong>
        );
      }
      return <span key={`${lineKey}-${idx}`}>{part}</span>;
    });
  };

  return (
    <div className="space-y-2 text-[14.5px] leading-relaxed text-slate-800">
      {lines.map((rawLine, idx) => {
        const line = rawLine.trim();
        if (!line) return <div key={idx} className="h-1" />;

        if (line.startsWith("- ") || line.startsWith("• ")) {
          return (
            <div key={idx} className="flex items-start gap-2.5">
              <span className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-indigo-500" />
              <p className="flex-1">{renderInline(line.slice(2), `b-${idx}`)}</p>
            </div>
          );
        }

        return <p key={idx}>{renderInline(line, `p-${idx}`)}</p>;
      })}
      {isStreaming && (
        <span
          className="inline-block h-4 w-1.5 animate-pulse rounded-sm bg-indigo-500 align-middle"
          aria-hidden="true"
        />
      )}
    </div>
  );
}

export function MessageBubble({
  message,
  onSelectCitation,
  onFeedback,
}: MessageBubbleProps) {
  if (message.role === "user") {
    return (
      <div className="flex animate-fade-in justify-end gap-2.5">
        <div className="max-w-[85%] rounded-2xl rounded-tr-md bg-indigo-600 px-4 py-2.5 text-[14.5px] leading-relaxed text-white shadow-sm sm:max-w-[75%]">
          <p className="whitespace-pre-wrap break-words">{message.content}</p>
        </div>
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-indigo-100 text-indigo-700">
          <User className="h-4 w-4" />
        </div>
      </div>
    );
  }

  const chips = buildCitationChips(
    message.citations ?? [],
    message.sources ?? [],
    message.citationsVerified ?? true
  );
  const feedback = message.feedback ?? { status: "idle" };
  const canGiveFeedback =
    !message.isStreaming && !message.error && Boolean(message.serverMessageId) && message.content.length > 0;

  return (
    <div className="flex animate-fade-in items-start gap-2.5 sm:gap-3">
      <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-white text-indigo-600 shadow-sm ring-1 ring-slate-200">
        <Sparkles className="h-4 w-4" />
      </div>

      <div className="min-w-0 flex-1 max-w-[92%] sm:max-w-[85%]">
        <div
          className={`rounded-2xl rounded-tl-md border bg-white px-4 py-3.5 shadow-sm sm:px-5 ${
            message.error
              ? "border-rose-200 bg-rose-50/50"
              : message.blocked
                ? "border-amber-200 bg-amber-50/40"
                : "border-slate-200/80"
          }`}
        >
          {/* Status Badges */}
          {!message.isStreaming && (message.blocked || message.refused) && (
            <div className="mb-2.5 flex items-center gap-1.5">
              {message.blocked ? (
                <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-[11px] font-medium text-rose-700 ring-1 ring-inset ring-rose-600/20">
                  <ShieldBan className="h-3 w-3" />
                  Blocked by safety guardrail
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                  <AlertTriangle className="h-3 w-3" />
                  Low-evidence refusal
                </span>
              )}
            </div>
          )}

          {/* Body / Streaming Loader / Error */}
          {message.error ? (
            <div className="flex items-start gap-2 text-sm text-rose-700">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
              <p>{message.error}</p>
            </div>
          ) : message.content ? (
            renderFormattedText(message.content, message.isStreaming)
          ) : (
            <div
              className="flex items-center gap-2 py-1 text-sm text-slate-500"
              aria-live="polite"
            >
              <span className="flex items-center gap-1">
                <span
                  className="h-2 w-2 rounded-full bg-indigo-500 animate-pulse-dot"
                  style={{ animationDelay: "0ms" }}
                />
                <span
                  className="h-2 w-2 rounded-full bg-indigo-500 animate-pulse-dot"
                  style={{ animationDelay: "180ms" }}
                />
                <span
                  className="h-2 w-2 rounded-full bg-indigo-500 animate-pulse-dot"
                  style={{ animationDelay: "360ms" }}
                />
              </span>
              <span className="text-xs font-medium text-slate-500">
                Searching manuals and generating response...
              </span>
            </div>
          )}

          {/* Citation Chips */}
          {!message.isStreaming && !message.error && (
            <div className="mt-3.5 border-t border-slate-100 pt-3">
              {chips.length > 0 ? (
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="mr-1 text-[11px] font-semibold uppercase tracking-wide text-slate-400">
                    Sources
                  </span>
                  {chips.map((chip) => (
                    <button
                      key={chip.id}
                      type="button"
                      onClick={() => onSelectCitation(chip)}
                      className="group inline-flex max-w-full items-center gap-1.5 rounded-full border border-indigo-200/80 bg-indigo-50/70 px-2.5 py-1 text-xs font-medium text-indigo-700 transition hover:border-indigo-300 hover:bg-indigo-100 focus:outline-none focus:ring-2 focus:ring-indigo-500/40"
                    >
                      <FileText className="h-3 w-3 shrink-0 text-indigo-500 group-hover:text-indigo-700" />
                      <span className="truncate">{chip.label}</span>
                    </button>
                  ))}
                </div>
              ) : (
                <p className="text-[11px] text-slate-400">
                  No source citations for this response.
                </p>
              )}
            </div>
          )}
        </div>

        {/* Footer Row: Feedback + Meta */}
        {!message.isStreaming && !message.error && (
          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 px-1">
            <div className="flex items-center gap-1.5">
              {canGiveFeedback && (
                <>
                  <button
                    type="button"
                    disabled={feedback.status === "submitting" || feedback.status === "submitted"}
                    onClick={() => onFeedback(message, "up")}
                    aria-label="Thumbs up"
                    aria-pressed={feedback.rating === "up"}
                    className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium transition ${
                      feedback.rating === "up" && feedback.status === "submitted"
                        ? "bg-emerald-50 text-emerald-700 ring-1 ring-inset ring-emerald-600/20"
                        : "text-slate-500 hover:bg-slate-200/70 hover:text-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
                    }`}
                  >
                    <ThumbsUp className="h-3.5 w-3.5" />
                    <span className="hidden sm:inline">Helpful</span>
                  </button>
                  <button
                    type="button"
                    disabled={feedback.status === "submitting" || feedback.status === "submitted"}
                    onClick={() => onFeedback(message, "down")}
                    aria-label="Thumbs down"
                    aria-pressed={feedback.rating === "down"}
                    className={`inline-flex items-center gap-1 rounded-lg px-2 py-1 text-xs font-medium transition ${
                      feedback.rating === "down" && feedback.status === "submitted"
                        ? "bg-rose-50 text-rose-700 ring-1 ring-inset ring-rose-600/20"
                        : "text-slate-500 hover:bg-slate-200/70 hover:text-slate-800 disabled:cursor-not-allowed disabled:opacity-50"
                    }`}
                  >
                    <ThumbsDown className="h-3.5 w-3.5" />
                    <span className="hidden sm:inline">Not helpful</span>
                  </button>

                  {feedback.status === "submitting" && (
                    <span className="text-[11px] text-slate-400">Saving...</span>
                  )}
                  {feedback.status === "submitted" && (
                    <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-600">
                      <Check className="h-3 w-3" />
                      Feedback saved
                    </span>
                  )}
                  {feedback.status === "error" && (
                    <span className="text-[11px] text-rose-600">
                      {feedback.error || "Failed to save feedback"}
                    </span>
                  )}
                </>
              )}
            </div>

            <div className="flex items-center gap-2 text-[11px] text-slate-400">
              {message.pipeline && (
                <span className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-500">
                  {message.pipeline}
                </span>
              )}
              {typeof message.piiEntitiesDetected === "number" &&
                message.piiEntitiesDetected > 0 && (
                  <span className="rounded bg-amber-50 px-1.5 py-0.5 text-[10px] text-amber-700">
                    {message.piiEntitiesDetected} PII masked
                  </span>
                )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
