"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  RotateCcw,
  SendHorizontal,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import { CitationModal } from "@/components/CitationModal";
import { MessageBubble } from "@/components/MessageBubble";
import { createFeedbackPayload, drainSSEBuffer } from "@/lib/stream";
import type {
  ChatMessage,
  CitationChipItem,
  FeedbackRating,
  HealthStatus,
  RetrievalScores,
  SourceChunk,
} from "@/lib/types";

const SUGGESTED_QUESTIONS = [
  "How often should the employee handbook be reviewed?",
  "What are the working hours or leave policy guidelines?",
  "What is the policy on dress code or attendance?",
  "Who won the 2022 FIFA World Cup final?",
];

function createClientId(prefix: string) {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
}

export function ChatInterface() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [globalError, setGlobalError] = useState<string | null>(null);
  const [selectedCitation, setSelectedCitation] = useState<CitationChipItem | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [healthState, setHealthState] = useState<"checking" | "online" | "offline">("checking");

  const abortRef = useRef<AbortController | null>(null);
  const scrollAnchorRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const checkHealth = useCallback(async () => {
    setHealthState("checking");
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) {
        setHealth(null);
        setHealthState("offline");
        return;
      }
      const data: HealthStatus = await res.json();
      setHealth(data);
      setHealthState("online");
    } catch {
      setHealth(null);
      setHealthState("offline");
    }
  }, []);

  useEffect(() => {
    checkHealth();
  }, [checkHealth]);

  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, isStreaming]);

  // Auto-resize textarea up to 140px
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 140)}px`;
  }, [input]);

  const stopStreaming = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
  }, []);

  const handleNewChat = useCallback(() => {
    stopStreaming();
    setMessages([]);
    setInput("");
    setGlobalError(null);
    setSelectedCitation(null);
    setIsStreaming(false);
    textareaRef.current?.focus();
  }, [stopStreaming]);

  const sendMessage = useCallback(
    async (rawQuestion: string) => {
      const question = rawQuestion.trim();
      if (!question || isStreaming) return;

      setGlobalError(null);
      setInput("");

      const userMsg: ChatMessage = {
        id: createClientId("usr"),
        role: "user",
        content: question,
        createdAt: new Date().toISOString(),
      };

      const assistantId = createClientId("ast");
      const assistantMsg: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        questionText: question,
        createdAt: new Date().toISOString(),
        isStreaming: true,
        citations: [],
        sources: [],
        feedback: { status: "idle" },
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setIsStreaming(true);

      const controller = new AbortController();
      abortRef.current = controller;

      const patchAssistant = (updater: (msg: ChatMessage) => ChatMessage) => {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? updater(m) : m))
        );
      };

      try {
        const res = await fetch("/api/ask/stream", {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Accept: "text/event-stream",
          },
          body: JSON.stringify({ question }),
          signal: controller.signal,
        });

        if (!res.ok || !res.body) {
          let detail = `Request failed with status ${res.status}.`;
          try {
            const errBody = await res.json();
            if (errBody?.detail) detail = String(errBody.detail);
          } catch {
            // Keep default detail
          }
          patchAssistant((m) => ({
            ...m,
            isStreaming: false,
            error: detail,
          }));
          setGlobalError(detail);
          return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;

          buffer += decoder.decode(value, { stream: true });
          const { events, remainder } = drainSSEBuffer(buffer);
          buffer = remainder;

          for (const evt of events) {
            if (evt.event === "start") {
              const serverMessageId =
                typeof evt.data.message_id === "string"
                  ? evt.data.message_id
                  : undefined;
              const pipeline =
                typeof evt.data.pipeline === "string"
                  ? evt.data.pipeline
                  : undefined;
              patchAssistant((m) => ({
                ...m,
                serverMessageId: serverMessageId ?? m.serverMessageId,
                pipeline: pipeline ?? m.pipeline,
              }));
            } else if (evt.event === "token") {
              const token = typeof evt.data.token === "string" ? evt.data.token : "";
              if (token) {
                patchAssistant((m) => ({
                  ...m,
                  content: m.content + token,
                }));
              }
            } else if (evt.event === "citations") {
              patchAssistant((m) => ({
                ...m,
                serverMessageId:
                  typeof evt.data.message_id === "string"
                    ? evt.data.message_id
                    : m.serverMessageId,
                status:
                  typeof evt.data.status === "string" ? evt.data.status : m.status,
                refused: Boolean(evt.data.refused),
                blocked: Boolean(evt.data.blocked),
                citations: Array.isArray(evt.data.citations)
                  ? (evt.data.citations as string[])
                  : [],
                citationsVerified:
                  typeof evt.data.citations_verified === "boolean"
                    ? evt.data.citations_verified
                    : true,
                sources: Array.isArray(evt.data.sources)
                  ? (evt.data.sources as SourceChunk[])
                  : [],
                retrievalScores: (evt.data.retrieval_scores ?? undefined) as
                  | RetrievalScores
                  | undefined,
                piiEntitiesDetected:
                  typeof evt.data.pii_entities_detected === "number"
                    ? evt.data.pii_entities_detected
                    : 0,
                pipeline:
                  typeof evt.data.pipeline === "string"
                    ? evt.data.pipeline
                    : m.pipeline,
                llmMode:
                  typeof evt.data.llm_mode === "string"
                    ? evt.data.llm_mode
                    : m.llmMode,
              }));
            } else if (evt.event === "error") {
              const detail =
                typeof evt.data.detail === "string"
                  ? evt.data.detail
                  : "An error occurred while streaming the response.";
              patchAssistant((m) => ({
                ...m,
                isStreaming: false,
                error: detail,
              }));
              setGlobalError(detail);
            } else if (evt.event === "done") {
              patchAssistant((m) => ({
                ...m,
                isStreaming: false,
                serverMessageId:
                  typeof evt.data.message_id === "string"
                    ? evt.data.message_id
                    : m.serverMessageId,
              }));
            }
          }
        }

        // Ensure streaming flag is always cleared when stream closes
        patchAssistant((m) => ({ ...m, isStreaming: false }));
      } catch (err) {
        if (err instanceof Error && err.name === "AbortError") {
          patchAssistant((m) => ({
            ...m,
            isStreaming: false,
            content: m.content || "Response generation stopped.",
          }));
        } else {
          const message =
            err instanceof Error
              ? err.message
              : "Network error while contacting the backend.";
          patchAssistant((m) => ({
            ...m,
            isStreaming: false,
            error: message,
          }));
          setGlobalError(message);
        }
      } finally {
        setIsStreaming(false);
        abortRef.current = null;
        textareaRef.current?.focus();
      }
    },
    [isStreaming]
  );

  const handleFeedback = useCallback(
    async (message: ChatMessage, rating: FeedbackRating) => {
      if (!message.serverMessageId) return;
      if (message.feedback?.status === "submitted" || message.feedback?.status === "submitting") {
        return;
      }

      const patchFeedback = (feedback: ChatMessage["feedback"]) => {
        setMessages((prev) =>
          prev.map((m) => (m.id === message.id ? { ...m, feedback } : m))
        );
      };

      patchFeedback({ status: "submitting", rating });

      try {
        const payload = createFeedbackPayload({
          messageId: message.serverMessageId,
          question: message.questionText ?? "",
          answer: message.content,
          rating,
          citations: message.citations ?? [],
        });

        const res = await fetch("/api/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });

        const data = await res.json().catch(() => ({}));

        if (res.status === 409) {
          patchFeedback({
            status: "submitted",
            rating,
            error: undefined,
          });
          return;
        }

        if (!res.ok) {
          patchFeedback({
            status: "error",
            rating: undefined,
            error: data?.detail ? String(data.detail) : `HTTP ${res.status}`,
          });
          return;
        }

        patchFeedback({
          status: "submitted",
          rating,
          createdAt: typeof data?.created_at === "string" ? data.created_at : undefined,
        });
      } catch {
        patchFeedback({
          status: "error",
          rating: undefined,
          error: "Could not reach feedback API.",
        });
      }
    },
    []
  );

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      if (input.trim() && !isStreaming) {
        sendMessage(input);
      }
    }
  };

  return (
    <div className="flex h-dvh flex-col bg-[#f7f8fa]">
      {/* Header */}
      <header className="sticky top-0 z-20 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-4xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-sm font-semibold leading-tight text-slate-900 sm:text-base">
                PolicyLens RAG Chat
              </h1>
              <p className="text-[11px] text-slate-500">
                Day 20 · Streaming Frontend &amp; Citation Chips
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={checkHealth}
              title="Click to re-check backend connection"
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                healthState === "online"
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : healthState === "offline"
                    ? "border-rose-200 bg-rose-50 text-rose-700"
                    : "border-slate-200 bg-slate-50 text-slate-500"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  healthState === "online"
                    ? "bg-emerald-500"
                    : healthState === "offline"
                      ? "bg-rose-500"
                      : "animate-pulse bg-slate-400"
                }`}
              />
              <span className="hidden sm:inline">
                {healthState === "online"
                  ? `API Online${health?.pipeline_mode ? ` · ${health.pipeline_mode}` : ""}`
                  : healthState === "offline"
                    ? "API Offline"
                    : "Checking API..."}
              </span>
              <span className="sm:hidden">
                {healthState === "online"
                  ? "Online"
                  : healthState === "offline"
                    ? "Offline"
                    : "..."}
              </span>
            </button>

            {messages.length > 0 && (
              <button
                type="button"
                onClick={handleNewChat}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 shadow-xs transition hover:bg-slate-50"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">New chat</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {/* Global Error Banner */}
      {globalError && (
        <div className="mx-auto mt-3 w-full max-w-4xl px-4 sm:px-6">
          <div className="flex items-start justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800 shadow-xs">
            <div className="flex items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <p className="leading-relaxed">{globalError}</p>
            </div>
            <button
              type="button"
              onClick={() => setGlobalError(null)}
              aria-label="Dismiss error"
              className="rounded p-0.5 text-rose-500 hover:bg-rose-100"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>
      )}

      {/* Main Message Area */}
      <main className="flex-1 overflow-y-auto">
        <div className="mx-auto flex w-full max-w-4xl flex-col gap-5 px-4 py-6 sm:px-6">
          {messages.length === 0 ? (
            <div className="my-auto flex flex-col items-center py-8 text-center sm:py-16">
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600 ring-1 ring-indigo-100">
                <BookOpen className="h-7 w-7" />
              </div>
              <h2 className="text-xl font-semibold tracking-tight text-slate-900 sm:text-2xl">
                Ask the grounded RAG manuals
              </h2>
              <p className="mt-2 max-w-md text-sm leading-relaxed text-slate-500">
                Responses stream in real time from the existing FastAPI{" "}
                <code className="rounded bg-slate-200/70 px-1 py-0.5 font-mono text-xs text-slate-700">
                  /ask
                </code>{" "}
                RAG backend with verified citation chips and thumbs-up/down feedback.
              </p>

              <div className="mt-8 grid w-full max-w-2xl grid-cols-1 gap-2.5 sm:grid-cols-2">
                {SUGGESTED_QUESTIONS.map((q) => (
                  <button
                    key={q}
                    type="button"
                    onClick={() => sendMessage(q)}
                    disabled={isStreaming}
                    className="group flex items-start justify-between gap-2 rounded-xl border border-slate-200 bg-white px-4 py-3 text-left text-sm text-slate-700 shadow-sm transition hover:border-indigo-300 hover:bg-indigo-50/40 disabled:opacity-50"
                  >
                    <span className="leading-snug">{q}</span>
                    <SendHorizontal className="mt-0.5 h-3.5 w-3.5 shrink-0 text-slate-300 transition group-hover:text-indigo-500" />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                onSelectCitation={setSelectedCitation}
                onFeedback={handleFeedback}
              />
            ))
          )}
          <div ref={scrollAnchorRef} className="h-1" />
        </div>
      </main>

      {/* Composer Footer */}
      <footer className="sticky bottom-0 z-10 border-t border-slate-200/80 bg-white/95 backdrop-blur-md">
        <div className="mx-auto max-w-4xl px-4 py-3 sm:px-6 sm:py-4">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage(input);
            }}
            className="flex items-end gap-2 rounded-2xl border border-slate-300 bg-white p-2 shadow-sm transition focus-within:border-indigo-500 focus-within:ring-2 focus-within:ring-indigo-500/20"
          >
            <textarea
              ref={textareaRef}
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              disabled={isStreaming}
              placeholder="Ask a question about the indexed PDF manuals..."
              aria-label="Ask a question"
              className="max-h-36 flex-1 resize-none bg-transparent px-2.5 py-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
            />

            {isStreaming ? (
              <button
                type="button"
                onClick={stopStreaming}
                aria-label="Stop generating"
                className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-xl bg-slate-900 px-3.5 text-xs font-medium text-white transition hover:bg-slate-800"
              >
                <Square className="h-3 w-3 fill-current" />
                <span>Stop</span>
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim() || isStreaming}
                aria-label="Send message"
                className="inline-flex h-9 shrink-0 items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 text-xs font-medium text-white shadow-sm transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-400 disabled:shadow-none"
              >
                <SendHorizontal className="h-3.5 w-3.5" />
                <span>Send</span>
              </button>
            )}
          </form>
          <p className="mt-2 text-center text-[11px] text-slate-400">
            Press <kbd className="rounded border border-slate-200 bg-slate-50 px-1 py-0.5 font-mono text-[10px] text-slate-500">Enter</kbd> to send ·{" "}
            <kbd className="rounded border border-slate-200 bg-slate-50 px-1 py-0.5 font-mono text-[10px] text-slate-500">Shift+Enter</kbd> for a new line · Grounded citations only
          </p>
        </div>
      </footer>

      {/* Citation Details Modal */}
      <CitationModal
        citation={selectedCitation}
        onClose={() => setSelectedCitation(null)}
      />
    </div>
  );
}
