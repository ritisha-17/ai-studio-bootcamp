"use client";

import { useEffect } from "react";
import { BookOpen, CheckCircle2, FileText, Hash, ShieldAlert, X } from "lucide-react";
import type { CitationChipItem } from "@/lib/types";
import { formatSourceDisplayName } from "@/lib/stream";

interface CitationModalProps {
  citation: CitationChipItem | null;
  onClose: () => void;
}

export function CitationModal({ citation, onClose }: CitationModalProps) {
  useEffect(() => {
    if (!citation) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [citation, onClose]);

  if (!citation) return null;

  const displayName = formatSourceDisplayName(citation.source);

  return (
    <div
      className="fixed inset-0 z-50 flex items-end justify-center bg-slate-900/40 p-0 backdrop-blur-[2px] sm:items-center sm:p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="citation-modal-title"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg animate-fade-in rounded-t-2xl border border-slate-200 bg-white shadow-2xl sm:rounded-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-slate-100 px-5 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600">
              <FileText className="h-5 w-5" />
            </div>
            <div>
              <h2
                id="citation-modal-title"
                className="text-base font-semibold text-slate-900"
              >
                {displayName}
              </h2>
              <p className="text-xs text-slate-500">
                Source file: <span className="font-mono">{citation.source}</span>
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            aria-label="Close citation details"
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-100 hover:text-slate-600"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 px-5 py-4">
          <div className="flex flex-wrap items-center gap-2">
            {citation.page !== null && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700">
                <BookOpen className="h-3.5 w-3.5 text-slate-500" />
                Page {citation.page}
              </span>
            )}
            {citation.chunk_id !== null && citation.chunk_id !== undefined && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-slate-100 px-3 py-1 text-xs font-medium text-slate-700">
                <Hash className="h-3.5 w-3.5 text-slate-500" />
                Chunk {citation.chunk_id}
              </span>
            )}
            {citation.verified ? (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 ring-1 ring-inset ring-emerald-600/20">
                <CheckCircle2 className="h-3.5 w-3.5" />
                Verified citation
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-3 py-1 text-xs font-medium text-amber-700 ring-1 ring-inset ring-amber-600/20">
                <ShieldAlert className="h-3.5 w-3.5" />
                Unverified
              </span>
            )}
          </div>

          {(citation.dense_score !== null && citation.dense_score !== undefined) ||
          (citation.rerank_score !== null && citation.rerank_score !== undefined) ? (
            <div className="grid grid-cols-2 gap-3 rounded-xl border border-slate-100 bg-slate-50/80 p-3">
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Dense Similarity
                </p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-slate-800">
                  {citation.dense_score !== null && citation.dense_score !== undefined
                    ? citation.dense_score.toFixed(4)
                    : "—"}
                </p>
              </div>
              <div>
                <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">
                  Cross-Encoder Rerank
                </p>
                <p className="mt-0.5 font-mono text-sm font-semibold text-slate-800">
                  {citation.rerank_score !== null && citation.rerank_score !== undefined
                    ? citation.rerank_score.toFixed(4)
                    : "—"}
                </p>
              </div>
            </div>
          ) : null}

          <div>
            <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-slate-500">
              Retrieved Excerpt
            </p>
            {citation.excerpt ? (
              <blockquote className="max-h-56 overflow-y-auto rounded-xl border border-indigo-100 bg-indigo-50/40 p-3.5 text-sm leading-relaxed text-slate-700">
                “{citation.excerpt}”
              </blockquote>
            ) : (
              <p className="rounded-xl border border-dashed border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-500">
                No excerpt text was included by the backend for this citation reference (
                <span className="font-mono">{citation.raw}</span>).
              </p>
            )}
          </div>
        </div>

        <div className="flex items-center justify-between border-t border-slate-100 px-5 py-3">
          <span className="truncate font-mono text-[11px] text-slate-400">
            {citation.raw}
          </span>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-slate-900 px-3.5 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
